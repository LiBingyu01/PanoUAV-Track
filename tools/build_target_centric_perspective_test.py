#!/usr/bin/env python3
"""Build target-centric rectilinear test sequences from ERP annotations.

Each source tracking target becomes one output sequence. The virtual camera is
oriented independently on every visible GT frame, with longitude unwrapped
over time. Source targets in this dataset are visible from frame 1 through a
contiguous prefix; trailing absent frames are omitted because they have no GT
center from which to define the target-centric camera.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import copy
import csv
from dataclasses import asdict, dataclass
import json
import math
import os
from pathlib import Path
import re
import shutil
import sys
from typing import Any, Dict, Iterable, Mapping, Optional, Sequence, Tuple

import cv2
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from pano_track.benchmark import TrackingTask, _load_sequence_tasks
from pano_track.geometry import circular_center
from pano_track.metrics import _frame_segments


DOMAINS = ("light", "night", "simulation")
HFOV_DEG = 90.0
VFOV_DEG = 90.0
OUTPUT_WIDTH = 480
OUTPUT_HEIGHT = 480
BOUNDARY_SAMPLES = (64, 128, 256)
CONVERGENCE_THRESHOLD_PX = 0.5
CENTER_WARNING_THRESHOLD_PX = 2.0
EXPECTED_TASKS = 558
CORNER_REFINEMENT_PADDING_PX = 1.0
MIN_CORNER_DIMENSION_RATIO = 0.5
MIN_CORNER_AREA_RATIO = 0.6
ELLIPSE_BOUNDARY_SAMPLES = (64, 128, 256)
ELLIPSE_REFINEMENT_PADDING_PX = 2.0
MIN_ELLIPSE_DIMENSION_RATIO = 0.7
MIN_ELLIPSE_AREA_RATIO = 0.65
MAX_ELLIPSE_AREA_RATIO = 0.95
BBOX_PROJECTION_STRATEGY = "guarded_corner_and_ellipse_refinement_v3"

cv2.setNumThreads(1)


@dataclass(frozen=True)
class BuildConfig:
    input_root: str
    output_root: str
    visualization_root: Optional[str]
    visualization_count: int
    jpeg_quality: int
    resume: bool
    overwrite: bool
    center_warning_threshold: float


@dataclass(frozen=True)
class FrameProjection:
    frame_id: int
    raw_yaw: float
    unwrapped_yaw: float
    pitch: float
    source_bbox: Tuple[float, float, float, float]
    perspective_bbox: Optional[Tuple[float, float, float, float]]
    dense_boundary_bbox: Optional[Tuple[float, float, float, float]]
    corner_bbox: Optional[Tuple[float, float, float, float]]
    corner_refined_bbox: Optional[Tuple[float, float, float, float]]
    ellipse_bbox: Optional[Tuple[float, float, float, float]]
    bbox_refinement_applied: bool
    corner_refinement_applied: bool
    ellipse_refinement_applied: bool
    bbox_area_reduction: float
    ellipse_convergence_error_px: Optional[float]
    center_error_px: Optional[float]
    convergence_error_px: Optional[float]
    source_occluded: bool


@dataclass(frozen=True)
class TargetPlan:
    task: TrackingTask
    generated_sequence: str
    frames: Tuple[FrameProjection, ...]
    cross_seam_events: Tuple[int, ...]
    source_seam_bbox_frames: int


def wrap_to_180(angle_degrees: float) -> float:
    """Wrap an angle difference to [-180, 180)."""

    return (float(angle_degrees) + 180.0) % 360.0 - 180.0


def unwrap_longitudes(raw_yaws: Sequence[float]) -> Tuple[float, ...]:
    if not raw_yaws:
        return tuple()
    result = [float(raw_yaws[0])]
    for raw_previous, raw_current in zip(raw_yaws, raw_yaws[1:]):
        result.append(result[-1] + wrap_to_180(raw_current - raw_previous))
    return tuple(result)


def camera_basis(yaw_degrees: float, pitch_degrees: float) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return camera right, up, and forward axes in the repository world frame."""

    yaw = math.radians(yaw_degrees)
    pitch = math.radians(pitch_degrees)
    sin_yaw, cos_yaw = math.sin(yaw), math.cos(yaw)
    sin_pitch, cos_pitch = math.sin(pitch), math.cos(pitch)
    right = np.asarray((-sin_yaw, cos_yaw, 0.0), dtype=np.float64)
    up = np.asarray(
        (-sin_pitch * cos_yaw, -sin_pitch * sin_yaw, cos_pitch),
        dtype=np.float64,
    )
    forward = np.asarray(
        (cos_pitch * cos_yaw, cos_pitch * sin_yaw, sin_pitch),
        dtype=np.float64,
    )
    return right, up, forward


def erp_pixels_to_unit_sphere(xs: np.ndarray, ys: np.ndarray, width: int, height: int) -> np.ndarray:
    longitude = 2.0 * math.pi * (np.asarray(xs, dtype=np.float64) / float(width)) - math.pi
    latitude = math.pi / 2.0 - math.pi * (np.asarray(ys, dtype=np.float64) / float(height))
    cos_latitude = np.cos(latitude)
    return np.stack(
        (
            cos_latitude * np.cos(longitude),
            cos_latitude * np.sin(longitude),
            np.sin(latitude),
        ),
        axis=-1,
    )


def project_unit_sphere(
    points: np.ndarray,
    yaw_degrees: float,
    pitch_degrees: float,
    width: int = OUTPUT_WIDTH,
    height: int = OUTPUT_HEIGHT,
    hfov_degrees: float = HFOV_DEG,
    vfov_degrees: float = VFOV_DEG,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    right, up, forward = camera_basis(yaw_degrees, pitch_degrees)
    camera_x = points @ right
    camera_y = points @ up
    camera_z = points @ forward
    valid = camera_z > 1e-9
    focal_x = (width / 2.0) / math.tan(math.radians(hfov_degrees) / 2.0)
    focal_y = (height / 2.0) / math.tan(math.radians(vfov_degrees) / 2.0)
    projected_x = np.full(camera_z.shape, np.nan, dtype=np.float64)
    projected_y = np.full(camera_z.shape, np.nan, dtype=np.float64)
    projected_x[valid] = width / 2.0 + focal_x * camera_x[valid] / camera_z[valid]
    projected_y[valid] = height / 2.0 - focal_y * camera_y[valid] / camera_z[valid]
    return projected_x, projected_y, valid


def sample_bbox_boundary(
    bbox: Sequence[float],
    samples_per_edge: int,
) -> Tuple[np.ndarray, np.ndarray]:
    if samples_per_edge < 2:
        raise ValueError("samples_per_edge must be at least 2")
    x, y, width, height = (float(value) for value in bbox)
    horizontal = np.linspace(x, x + width, samples_per_edge, dtype=np.float64)
    vertical = np.linspace(y, y + height, samples_per_edge, dtype=np.float64)
    xs = np.concatenate(
        (
            horizontal,
            horizontal,
            np.full(samples_per_edge, x, dtype=np.float64),
            np.full(samples_per_edge, x + width, dtype=np.float64),
        )
    )
    ys = np.concatenate(
        (
            np.full(samples_per_edge, y, dtype=np.float64),
            np.full(samples_per_edge, y + height, dtype=np.float64),
            vertical,
            vertical,
        )
    )
    return xs, ys


def project_bbox_boundary(
    bbox: Sequence[float],
    erp_width: int,
    erp_height: int,
    yaw_degrees: float,
    pitch_degrees: float,
    samples_per_edge: int,
    output_width: int = OUTPUT_WIDTH,
    output_height: int = OUTPUT_HEIGHT,
) -> Optional[Tuple[float, float, float, float]]:
    xs, ys = sample_bbox_boundary(bbox, samples_per_edge)
    points = erp_pixels_to_unit_sphere(xs, ys, erp_width, erp_height)
    projected_x, projected_y, valid = project_unit_sphere(
        points,
        yaw_degrees,
        pitch_degrees,
        width=output_width,
        height=output_height,
    )
    if not np.any(valid):
        return None
    projected_x = projected_x[valid]
    projected_y = projected_y[valid]
    if not np.isfinite(projected_x).all() or not np.isfinite(projected_y).all():
        return None
    xmin = float(np.clip(np.min(projected_x), 0.0, float(output_width)))
    ymin = float(np.clip(np.min(projected_y), 0.0, float(output_height)))
    xmax = float(np.clip(np.max(projected_x), 0.0, float(output_width)))
    ymax = float(np.clip(np.max(projected_y), 0.0, float(output_height)))
    if xmax <= xmin or ymax <= ymin:
        return None
    return (xmin, ymin, xmax - xmin, ymax - ymin)


def bbox_edges(bbox: Sequence[float]) -> np.ndarray:
    x, y, width, height = (float(value) for value in bbox)
    return np.asarray((x, y, x + width, y + height), dtype=np.float64)


def adaptive_project_bbox(
    bbox: Sequence[float],
    erp_width: int,
    erp_height: int,
    yaw_degrees: float,
    pitch_degrees: float,
) -> Tuple[Optional[Tuple[float, float, float, float]], Optional[float], Mapping[int, Optional[Tuple[float, float, float, float]]]]:
    candidates = {
        samples: project_bbox_boundary(
            bbox,
            erp_width,
            erp_height,
            yaw_degrees,
            pitch_degrees,
            samples,
        )
        for samples in BOUNDARY_SAMPLES
    }
    final_bbox = candidates[BOUNDARY_SAMPLES[-1]]
    previous_bbox = candidates[BOUNDARY_SAMPLES[-2]]
    convergence_error = None
    if final_bbox is not None and previous_bbox is not None:
        convergence_error = float(
            np.max(np.abs(bbox_edges(final_bbox) - bbox_edges(previous_bbox)))
        )
    return final_bbox, convergence_error, candidates


def refine_projected_bbox(
    dense_bbox: Optional[Sequence[float]],
    corner_bbox: Optional[Sequence[float]],
    padding_px: float = CORNER_REFINEMENT_PADDING_PX,
) -> Tuple[Optional[Tuple[float, float, float, float]], bool, float]:
    """Tighten curvature inflation while rejecting degenerate polar corner boxes.

    Dense boundary projection remains the safety envelope. Four projected
    corners better approximate the visible object extent when an ERP rectangle
    bends strongly after rectilinear projection, but they can collapse for
    near-polar or near-360-degree boxes. Ratio gates keep those cases on the
    dense result, and the padded refined box is always contained by it.
    """

    if dense_bbox is None:
        return None, False, 0.0
    dense = tuple(float(value) for value in dense_bbox)
    if corner_bbox is None:
        return dense, False, 0.0
    corner = tuple(float(value) for value in corner_bbox)
    if dense[2] <= 0.0 or dense[3] <= 0.0 or corner[2] <= 0.0 or corner[3] <= 0.0:
        return dense, False, 0.0
    width_ratio = corner[2] / dense[2]
    height_ratio = corner[3] / dense[3]
    area_ratio = width_ratio * height_ratio
    if (
        min(width_ratio, height_ratio) < MIN_CORNER_DIMENSION_RATIO
        or area_ratio < MIN_CORNER_AREA_RATIO
    ):
        return dense, False, 0.0

    dense_edges = bbox_edges(dense)
    corner_edges = bbox_edges(corner)
    refined_edges = np.asarray(
        (
            max(dense_edges[0], corner_edges[0] - padding_px),
            max(dense_edges[1], corner_edges[1] - padding_px),
            min(dense_edges[2], corner_edges[2] + padding_px),
            min(dense_edges[3], corner_edges[3] + padding_px),
        ),
        dtype=np.float64,
    )
    if refined_edges[2] <= refined_edges[0] or refined_edges[3] <= refined_edges[1]:
        return dense, False, 0.0
    center_x = OUTPUT_WIDTH / 2.0
    center_y = OUTPUT_HEIGHT / 2.0
    if not (
        refined_edges[0] <= center_x <= refined_edges[2]
        and refined_edges[1] <= center_y <= refined_edges[3]
    ):
        return dense, False, 0.0
    refined = (
        float(refined_edges[0]),
        float(refined_edges[1]),
        float(refined_edges[2] - refined_edges[0]),
        float(refined_edges[3] - refined_edges[1]),
    )
    dense_area = dense[2] * dense[3]
    refined_area = refined[2] * refined[3]
    reduction = max(0.0, 1.0 - refined_area / dense_area)
    applied = bool(np.max(np.abs(refined_edges - dense_edges)) > 1e-9)
    return refined, applied, reduction if applied else 0.0


def project_bbox_ellipse(
    bbox: Sequence[float],
    erp_width: int,
    erp_height: int,
    yaw_degrees: float,
    pitch_degrees: float,
    samples: int,
    output_width: int = OUTPUT_WIDTH,
    output_height: int = OUTPUT_HEIGHT,
) -> Optional[Tuple[float, float, float, float]]:
    """Project an inscribed ellipse used as a geometry-only support prior."""

    if samples < 4:
        raise ValueError("Ellipse boundary samples must be at least 4")
    x, y, width, height = (float(value) for value in bbox)
    angles = np.linspace(0.0, 2.0 * math.pi, samples, endpoint=False, dtype=np.float64)
    xs = x + width / 2.0 + width / 2.0 * np.cos(angles)
    ys = y + height / 2.0 + height / 2.0 * np.sin(angles)
    points = erp_pixels_to_unit_sphere(xs, ys, erp_width, erp_height)
    projected_x, projected_y, valid = project_unit_sphere(
        points,
        yaw_degrees,
        pitch_degrees,
        width=output_width,
        height=output_height,
    )
    if not np.any(valid):
        return None
    projected_x = projected_x[valid]
    projected_y = projected_y[valid]
    if not np.isfinite(projected_x).all() or not np.isfinite(projected_y).all():
        return None
    xmin = float(np.clip(np.min(projected_x), 0.0, float(output_width)))
    ymin = float(np.clip(np.min(projected_y), 0.0, float(output_height)))
    xmax = float(np.clip(np.max(projected_x), 0.0, float(output_width)))
    ymax = float(np.clip(np.max(projected_y), 0.0, float(output_height)))
    if xmax <= xmin or ymax <= ymin:
        return None
    return (xmin, ymin, xmax - xmin, ymax - ymin)


def adaptive_project_bbox_ellipse(
    bbox: Sequence[float],
    erp_width: int,
    erp_height: int,
    yaw_degrees: float,
    pitch_degrees: float,
) -> Tuple[
    Optional[Tuple[float, float, float, float]],
    Optional[float],
    Mapping[int, Optional[Tuple[float, float, float, float]]],
]:
    candidates = {
        samples: project_bbox_ellipse(
            bbox,
            erp_width,
            erp_height,
            yaw_degrees,
            pitch_degrees,
            samples,
        )
        for samples in ELLIPSE_BOUNDARY_SAMPLES
    }
    final_bbox = candidates[ELLIPSE_BOUNDARY_SAMPLES[-1]]
    previous_bbox = candidates[ELLIPSE_BOUNDARY_SAMPLES[-2]]
    convergence_error = None
    if final_bbox is not None and previous_bbox is not None:
        convergence_error = float(
            np.max(np.abs(bbox_edges(final_bbox) - bbox_edges(previous_bbox)))
        )
    return final_bbox, convergence_error, candidates


def refine_projected_bbox_with_ellipse(
    current_bbox: Optional[Sequence[float]],
    dense_bbox: Optional[Sequence[float]],
    ellipse_bbox: Optional[Sequence[float]],
    padding_px: float = ELLIPSE_REFINEMENT_PADDING_PX,
) -> Tuple[Optional[Tuple[float, float, float, float]], bool, float]:
    """Remove projected empty corners using a conservative ellipse candidate."""

    if current_bbox is None:
        return None, False, 0.0
    current = tuple(float(value) for value in current_bbox)
    if dense_bbox is None or ellipse_bbox is None:
        return current, False, 0.0
    dense = tuple(float(value) for value in dense_bbox)
    ellipse = tuple(float(value) for value in ellipse_bbox)
    if min((*current[2:], *dense[2:], *ellipse[2:])) <= 0.0:
        return current, False, 0.0

    dense_edges = bbox_edges(dense)
    ellipse_edges = bbox_edges(ellipse)
    candidate_edges = np.asarray(
        (
            max(dense_edges[0], ellipse_edges[0] - padding_px),
            max(dense_edges[1], ellipse_edges[1] - padding_px),
            min(dense_edges[2], ellipse_edges[2] + padding_px),
            min(dense_edges[3], ellipse_edges[3] + padding_px),
        ),
        dtype=np.float64,
    )
    candidate_width = float(candidate_edges[2] - candidate_edges[0])
    candidate_height = float(candidate_edges[3] - candidate_edges[1])
    if candidate_width <= 0.0 or candidate_height <= 0.0:
        return current, False, 0.0
    width_ratio = candidate_width / current[2]
    height_ratio = candidate_height / current[3]
    area_ratio = width_ratio * height_ratio
    center_x = OUTPUT_WIDTH / 2.0
    center_y = OUTPUT_HEIGHT / 2.0
    contains_target_center = (
        candidate_edges[0] <= center_x <= candidate_edges[2]
        and candidate_edges[1] <= center_y <= candidate_edges[3]
    )
    if (
        not contains_target_center
        or min(width_ratio, height_ratio) < MIN_ELLIPSE_DIMENSION_RATIO
        or area_ratio < MIN_ELLIPSE_AREA_RATIO
        or area_ratio > MAX_ELLIPSE_AREA_RATIO
    ):
        return current, False, 0.0
    candidate = (
        float(candidate_edges[0]),
        float(candidate_edges[1]),
        candidate_width,
        candidate_height,
    )
    return candidate, True, 1.0 - area_ratio


def projected_bbox_center_error(bbox: Sequence[float]) -> float:
    x, y, width, height = (float(value) for value in bbox)
    return float(math.hypot(x + width / 2.0 - OUTPUT_WIDTH / 2.0, y + height / 2.0 - OUTPUT_HEIGHT / 2.0))


def _camera_ray_grid(
    width: int = OUTPUT_WIDTH,
    height: int = OUTPUT_HEIGHT,
    hfov_degrees: float = HFOV_DEG,
    vfov_degrees: float = VFOV_DEG,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    focal_x = (width / 2.0) / math.tan(math.radians(hfov_degrees) / 2.0)
    focal_y = (height / 2.0) / math.tan(math.radians(vfov_degrees) / 2.0)
    pixel_x, pixel_y = np.meshgrid(
        np.arange(width, dtype=np.float32),
        np.arange(height, dtype=np.float32),
    )
    camera_x = (pixel_x - width / 2.0) / focal_x
    camera_y = -(pixel_y - height / 2.0) / focal_y
    camera_z = np.ones_like(camera_x)
    norm = np.sqrt(camera_x * camera_x + camera_y * camera_y + camera_z * camera_z)
    return camera_x / norm, camera_y / norm, camera_z / norm


CAMERA_RAYS = _camera_ray_grid()


def render_perspective(
    erp_image: np.ndarray,
    yaw_degrees: float,
    pitch_degrees: float,
) -> np.ndarray:
    if erp_image.ndim != 3 or erp_image.shape[2] != 3:
        raise ValueError(f"Expected a BGR image, got {erp_image.shape}")
    source_height, source_width = erp_image.shape[:2]
    right, up, forward = camera_basis(yaw_degrees, pitch_degrees)
    camera_x, camera_y, camera_z = CAMERA_RAYS
    world_x = camera_x * right[0] + camera_y * up[0] + camera_z * forward[0]
    world_y = camera_x * right[1] + camera_y * up[1] + camera_z * forward[1]
    world_z = camera_x * right[2] + camera_y * up[2] + camera_z * forward[2]
    longitude = np.arctan2(world_y, world_x)
    latitude = np.arcsin(np.clip(world_z, -1.0, 1.0))
    map_x = np.mod((longitude + math.pi) / (2.0 * math.pi) * source_width, source_width).astype(np.float32)
    map_y = np.clip((math.pi / 2.0 - latitude) / math.pi * source_height, 0.0, source_height - 1.0).astype(np.float32)
    return cv2.remap(
        erp_image,
        map_x,
        map_y,
        interpolation=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REPLICATE,
    )


def generated_sequence_name(source_sequence: str, track_id: int) -> str:
    return f"{source_sequence}_track{int(track_id):03d}"


def _visible_prefix_length(task: TrackingTask) -> int:
    present = [frame.is_present for frame in task.ground_truth]
    if not present or not present[0]:
        raise ValueError(f"{task.task_id}: target must be present in frame 1")
    last_visible = max(index for index, value in enumerate(present, start=1) if value)
    if not all(present[:last_visible]) or any(present[last_visible:]):
        raise ValueError(f"{task.task_id}: only a contiguous visible prefix is supported")
    return last_visible


def build_target_plan(task: TrackingTask) -> TargetPlan:
    frame_count = _visible_prefix_length(task)
    raw_yaws = []
    pitches = []
    source_bboxes = []
    source_occluded = []
    for frame in task.ground_truth[:frame_count]:
        segments = _frame_segments(frame)
        center_x, center_y = circular_center(segments, task.width)
        raw_yaws.append(360.0 * center_x / task.width - 180.0)
        pitches.append(90.0 - 180.0 * center_y / task.height)
        source_bboxes.append(frame.circular_bbox(task.width, task.height))
        source_occluded.append(any(segment.occluded for segment in frame.segments if segment.visible))
    unwrapped_yaws = unwrap_longitudes(raw_yaws)
    events = tuple(
        frame_id
        for frame_id in range(2, frame_count + 1)
        if abs(raw_yaws[frame_id - 1] - raw_yaws[frame_id - 2]) > 180.0
    )

    projections = []
    for frame_id, (raw_yaw, yaw, pitch, bbox, occluded) in enumerate(
        zip(raw_yaws, unwrapped_yaws, pitches, source_bboxes, source_occluded),
        start=1,
    ):
        dense_bbox, convergence_error, _candidates = adaptive_project_bbox(
            bbox,
            task.width,
            task.height,
            yaw,
            pitch,
        )
        corner_bbox = project_bbox_boundary(
            bbox,
            task.width,
            task.height,
            yaw,
            pitch,
            samples_per_edge=2,
        )
        corner_refined_bbox, corner_refinement_applied, _corner_area_reduction = refine_projected_bbox(
            dense_bbox,
            corner_bbox,
        )
        ellipse_bbox, ellipse_convergence_error, _ellipse_candidates = adaptive_project_bbox_ellipse(
            bbox,
            task.width,
            task.height,
            yaw,
            pitch,
        )
        projected_bbox, ellipse_refinement_applied, _ellipse_area_reduction = (
            refine_projected_bbox_with_ellipse(
                corner_refined_bbox,
                dense_bbox,
                ellipse_bbox,
            )
        )
        refinement_applied = corner_refinement_applied or ellipse_refinement_applied
        area_reduction = 0.0
        if projected_bbox is not None and dense_bbox is not None:
            area_reduction = max(
                0.0,
                1.0
                - projected_bbox[2] * projected_bbox[3]
                / (dense_bbox[2] * dense_bbox[3]),
            )
        center_error = None if projected_bbox is None else projected_bbox_center_error(projected_bbox)
        projections.append(
            FrameProjection(
                frame_id=frame_id,
                raw_yaw=raw_yaw,
                unwrapped_yaw=yaw,
                pitch=pitch,
                source_bbox=tuple(float(value) for value in bbox),
                perspective_bbox=projected_bbox,
                dense_boundary_bbox=dense_bbox,
                corner_bbox=corner_bbox,
                corner_refined_bbox=corner_refined_bbox,
                ellipse_bbox=ellipse_bbox,
                bbox_refinement_applied=refinement_applied,
                corner_refinement_applied=corner_refinement_applied,
                ellipse_refinement_applied=ellipse_refinement_applied,
                bbox_area_reduction=area_reduction,
                ellipse_convergence_error_px=ellipse_convergence_error,
                center_error_px=center_error,
                convergence_error_px=convergence_error,
                source_occluded=occluded,
            )
        )
    return TargetPlan(
        task=task,
        generated_sequence=generated_sequence_name(task.sequence_name, task.track_id),
        frames=tuple(projections),
        cross_seam_events=events,
        source_seam_bbox_frames=sum(frame.crosses_seam for frame in task.ground_truth[:frame_count]),
    )


def _format_float(value: float) -> str:
    text = f"{float(value):.6f}"
    return text.rstrip("0").rstrip(".") if "." in text else text


def _write_json(path: Path, value: Mapping[str, Any]) -> None:
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def _task_object(task: TrackingTask) -> Dict[str, Any]:
    source = json.loads((task.annotation_dir / "objects.json").read_text(encoding="utf-8"))
    matches = [copy.deepcopy(item) for item in source["objects"] if int(item["track_id"]) == task.track_id]
    if len(matches) != 1:
        raise ValueError(f"{task.task_id}: expected exactly one objects.json entry")
    return matches[0]


def _sequence_metadata(plan: TargetPlan) -> Dict[str, Any]:
    source = json.loads((plan.task.annotation_dir / "sequence.json").read_text(encoding="utf-8"))
    source.update(
        {
            "name": plan.generated_sequence,
            "num_frames": len(plan.frames),
            "width": OUTPUT_WIDTH,
            "height": OUTPUT_HEIGHT,
            "projection": "rectilinear",
            "num_targets": 1,
            "bbox_format": "xywh",
            "first_frame_only_initialization": True,
            "allow_new_targets": False,
            "source_domain": plan.task.domain,
            "source_sequence": plan.task.sequence_name,
            "source_track_id": plan.task.track_id,
            "camera_mode": "gt_target_centric",
            "hfov_deg": HFOV_DEG,
            "vfov_deg": VFOV_DEG,
        }
    )
    return source


def _meta_document(plan: TargetPlan, center_warning_threshold: float) -> Dict[str, Any]:
    valid_errors = [frame.center_error_px for frame in plan.frames if frame.center_error_px is not None]
    convergence_errors = [
        frame.convergence_error_px
        for frame in plan.frames
        if frame.convergence_error_px is not None
    ]
    bbox_failures = sum(frame.perspective_bbox is None for frame in plan.frames)
    convergence_failures = sum(
        value is None or value >= CONVERGENCE_THRESHOLD_PX
        for value in (frame.convergence_error_px for frame in plan.frames)
    )
    return {
        "source_domain": plan.task.domain,
        "source_sequence": plan.task.sequence_name,
        "source_track_id": plan.task.track_id,
        "generated_sequence": plan.generated_sequence,
        "projection": "rectilinear",
        "camera_mode": "gt_target_centric",
        "hfov_deg": HFOV_DEG,
        "vfov_deg": VFOV_DEG,
        "width": OUTPUT_WIDTH,
        "height": OUTPUT_HEIGHT,
        "num_frames": len(plan.frames),
        "source_num_frames": len(plan.task.frames),
        "omitted_trailing_absent_frames": len(plan.task.frames) - len(plan.frames),
        "mean_center_error_px": float(np.mean(valid_errors)) if valid_errors else None,
        "max_center_error_px": max(valid_errors) if valid_errors else None,
        "center_warning_frames": sum(
            value is not None and value > center_warning_threshold
            for value in (frame.center_error_px for frame in plan.frames)
        ),
        "center_warning_threshold_px": center_warning_threshold,
        "cross_seam_events": len(plan.cross_seam_events),
        "cross_seam_event_frames": list(plan.cross_seam_events),
        "source_seam_bbox_frames": plan.source_seam_bbox_frames,
        "bbox_projection_failures": bbox_failures,
        "bbox_convergence_failures": convergence_failures,
        "max_bbox_convergence_error_px": max(convergence_errors) if convergence_errors else None,
        "boundary_samples_per_edge": list(BOUNDARY_SAMPLES),
        "bbox_convergence_threshold_px": CONVERGENCE_THRESHOLD_PX,
        "bbox_projection_strategy": BBOX_PROJECTION_STRATEGY,
        "corner_refinement_padding_px": CORNER_REFINEMENT_PADDING_PX,
        "min_corner_dimension_ratio": MIN_CORNER_DIMENSION_RATIO,
        "min_corner_area_ratio": MIN_CORNER_AREA_RATIO,
        "ellipse_boundary_samples": list(ELLIPSE_BOUNDARY_SAMPLES),
        "ellipse_refinement_padding_px": ELLIPSE_REFINEMENT_PADDING_PX,
        "min_ellipse_dimension_ratio": MIN_ELLIPSE_DIMENSION_RATIO,
        "min_ellipse_area_ratio": MIN_ELLIPSE_AREA_RATIO,
        "max_ellipse_area_ratio": MAX_ELLIPSE_AREA_RATIO,
        "bbox_refined_frames": sum(frame.bbox_refinement_applied for frame in plan.frames),
        "bbox_corner_refined_frames": sum(
            frame.corner_refinement_applied for frame in plan.frames
        ),
        "bbox_ellipse_refined_frames": sum(
            frame.ellipse_refinement_applied for frame in plan.frames
        ),
        "bbox_ellipse_convergence_failures": sum(
            frame.ellipse_convergence_error_px is None
            or frame.ellipse_convergence_error_px >= CONVERGENCE_THRESHOLD_PX
            for frame in plan.frames
        ),
        "mean_bbox_area_reduction": float(
            np.mean([frame.bbox_area_reduction for frame in plan.frames])
        ),
        "frames": [
            {
                "frame_id": frame.frame_id,
                "source_frame_id": frame.frame_id,
                "raw_yaw": frame.raw_yaw,
                "unwrapped_yaw": frame.unwrapped_yaw,
                "pitch": frame.pitch,
                "source_bbox": list(frame.source_bbox),
                "perspective_bbox": (
                    None if frame.perspective_bbox is None else list(frame.perspective_bbox)
                ),
                "dense_boundary_bbox": (
                    None if frame.dense_boundary_bbox is None else list(frame.dense_boundary_bbox)
                ),
                "corner_bbox": None if frame.corner_bbox is None else list(frame.corner_bbox),
                "corner_refined_bbox": (
                    None
                    if frame.corner_refined_bbox is None
                    else list(frame.corner_refined_bbox)
                ),
                "ellipse_bbox": (
                    None if frame.ellipse_bbox is None else list(frame.ellipse_bbox)
                ),
                "bbox_refinement_applied": frame.bbox_refinement_applied,
                "corner_refinement_applied": frame.corner_refinement_applied,
                "ellipse_refinement_applied": frame.ellipse_refinement_applied,
                "bbox_area_reduction": frame.bbox_area_reduction,
                "ellipse_convergence_error_px": frame.ellipse_convergence_error_px,
                "center_error_px": frame.center_error_px,
                "bbox_convergence_error_px": frame.convergence_error_px,
            }
            for frame in plan.frames
        ],
    }


def _write_annotations(
    plan: TargetPlan,
    annotation_dir: Path,
    center_warning_threshold: float,
) -> Dict[str, Any]:
    annotation_dir.mkdir(parents=True, exist_ok=False)
    metadata = _meta_document(plan, center_warning_threshold)
    first_bbox = plan.frames[0].perspective_bbox
    if first_bbox is None:
        raise ValueError(f"{plan.task.task_id}: first-frame bbox projection failed")
    obj = _task_object(plan.task)
    obj["init_frame"] = 1
    obj["init_bbox"] = list(first_bbox)
    object_document = {
        "sequence": plan.generated_sequence,
        "bbox_format": "xywh",
        "objects": [obj],
        "source_sequence": plan.task.sequence_name,
        "source_track_id": plan.task.track_id,
    }
    _write_json(annotation_dir / "objects.json", object_document)
    _write_json(annotation_dir / "sequence.json", _sequence_metadata(plan))
    _write_json(annotation_dir / "perspective_meta.json", metadata)

    with (annotation_dir / "gt.txt").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        for frame in plan.frames:
            if frame.perspective_bbox is None:
                writer.writerow((frame.frame_id, plan.task.track_id, 0, 0, 0, 0, 0, 0, 0, 0))
                continue
            writer.writerow(
                (
                    frame.frame_id,
                    plan.task.track_id,
                    *(_format_float(value) for value in frame.perspective_bbox),
                    1,
                    int(frame.source_occluded),
                    0,
                    0,
                )
            )
    return metadata


def _output_is_complete(output_root: Path, domain: str, generated_sequence: str) -> Optional[Dict[str, Any]]:
    annotation_dir = output_root / domain / "annotations" / generated_sequence
    sequence_dir = output_root / domain / "sequences" / generated_sequence
    metadata_path = annotation_dir / "perspective_meta.json"
    if not metadata_path.is_file() or not sequence_dir.is_dir():
        return None
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    expected = int(metadata.get("num_frames", -1))
    if expected <= 0:
        return None
    image_count = sum(
        path.is_file() and path.suffix.lower() == ".jpg"
        for path in sequence_dir.iterdir()
    )
    gt_count = sum(1 for line in (annotation_dir / "gt.txt").read_text(encoding="utf-8").splitlines() if line)
    if image_count != expected or gt_count != expected:
        return None
    return metadata


def _safe_remove_output(path: Path, output_root: Path) -> None:
    resolved_parent = path.parent.resolve()
    if output_root.resolve() not in (resolved_parent, *resolved_parent.parents):
        raise ValueError(f"Refusing to remove path outside output root: {path}")
    if path.is_dir() and not path.is_symlink():
        shutil.rmtree(path)
    elif path.exists() or path.is_symlink():
        path.unlink()


def _draw_source_bbox(image: np.ndarray, task: TrackingTask, frame_id: int) -> None:
    for segment in task.ground_truth[frame_id - 1].segments:
        if not segment.visible:
            continue
        x, y, width, height = segment.xywh
        cv2.rectangle(
            image,
            (int(round(x)), int(round(y))),
            (int(round(x + width)), int(round(y + height))),
            (40, 230, 80),
            4,
            cv2.LINE_AA,
        )


def _draw_perspective_bbox(image: np.ndarray, bbox: Optional[Sequence[float]]) -> None:
    if bbox is None:
        return
    x, y, width, height = bbox
    cv2.rectangle(
        image,
        (int(round(x)), int(round(y))),
        (int(round(x + width)), int(round(y + height))),
        (40, 230, 80),
        2,
        cv2.LINE_AA,
    )
    cv2.drawMarker(
        image,
        (OUTPUT_WIDTH // 2, OUTPUT_HEIGHT // 2),
        (20, 50, 240),
        cv2.MARKER_CROSS,
        18,
        2,
        cv2.LINE_AA,
    )


def _sample_visualization_frames(plan: TargetPlan, count: int) -> Tuple[int, ...]:
    frame_count = len(plan.frames)
    selected = set()
    for event in plan.cross_seam_events:
        selected.update(frame for frame in (event - 1, event, event + 1) if 1 <= frame <= frame_count)
    pitch_order = sorted(plan.frames, key=lambda frame: abs(frame.pitch), reverse=True)
    selected.update(frame.frame_id for frame in pitch_order[:2])
    motion = []
    for previous, current in zip(plan.frames, plan.frames[1:]):
        motion.append((abs(wrap_to_180(current.raw_yaw - previous.raw_yaw)), current.frame_id))
    selected.update(frame_id for _delta, frame_id in sorted(motion, reverse=True)[:2])
    for value in np.linspace(1, frame_count, min(count, frame_count), dtype=int):
        selected.add(int(value))
        if len(selected) >= count:
            break
    ordered = sorted(selected)
    if len(ordered) > count:
        priority = set()
        for event in plan.cross_seam_events:
            priority.update(frame for frame in (event - 1, event, event + 1) if 1 <= frame <= frame_count)
        priority.update(frame.frame_id for frame in pitch_order[:2])
        priority.update(frame_id for _delta, frame_id in sorted(motion, reverse=True)[:2])
        keep = sorted(priority)
        keep.extend(frame for frame in ordered if frame not in priority)
        ordered = sorted(keep[:count])
    return tuple(ordered)


def _write_visualizations(
    plan: TargetPlan,
    sequence_dir: Path,
    visualization_root: Path,
    count: int,
) -> Tuple[str, ...]:
    output_dir = visualization_root / plan.task.domain / plan.generated_sequence
    output_dir.mkdir(parents=True, exist_ok=True)
    outputs = []
    for frame_id in _sample_visualization_frames(plan, count):
        source = cv2.imread(str(plan.task.frames[frame_id - 1]), cv2.IMREAD_COLOR)
        perspective = cv2.imread(str(sequence_dir / f"{frame_id:05d}.jpg"), cv2.IMREAD_COLOR)
        if source is None or perspective is None:
            raise FileNotFoundError(f"Could not read visualization frame {frame_id}")
        _draw_source_bbox(source, plan.task, frame_id)
        _draw_perspective_bbox(perspective, plan.frames[frame_id - 1].perspective_bbox)
        source = cv2.resize(source, (960, 480), interpolation=cv2.INTER_AREA)
        label = (
            f"frame {frame_id} | yaw {plan.frames[frame_id - 1].unwrapped_yaw:.2f} | "
            f"pitch {plan.frames[frame_id - 1].pitch:.2f}"
        )
        cv2.rectangle(source, (0, 0), (960, 36), (0, 0, 0), -1)
        cv2.putText(source, "ERP + GT | " + label, (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.56, (255, 255, 255), 1, cv2.LINE_AA)
        cv2.rectangle(perspective, (0, 0), (480, 36), (0, 0, 0), -1)
        cv2.putText(perspective, "Perspective + GT", (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.56, (255, 255, 255), 1, cv2.LINE_AA)
        composite = np.concatenate((source, perspective), axis=1)
        output = output_dir / f"frame_{frame_id:05d}.jpg"
        if not cv2.imwrite(str(output), composite, [cv2.IMWRITE_JPEG_QUALITY, 95]):
            raise OSError(f"Could not write {output}")
        outputs.append(str(output))
    return tuple(outputs)


def _summary_from_metadata(metadata: Mapping[str, Any], resumed: bool) -> Dict[str, Any]:
    center_count = int(metadata["num_frames"]) - int(metadata["bbox_projection_failures"])
    warning_threshold = float(
        metadata.get("center_warning_threshold_px", CENTER_WARNING_THRESHOLD_PX)
    )
    warning_samples = [
        {
            "frame_id": int(frame["frame_id"]),
            "center_error_px": float(frame["center_error_px"]),
        }
        for frame in metadata.get("frames", ())
        if frame.get("center_error_px") is not None
        and float(frame["center_error_px"]) > warning_threshold
    ][:5]
    return {
        "domain": metadata["source_domain"],
        "source_sequence": metadata["source_sequence"],
        "source_track_id": int(metadata["source_track_id"]),
        "generated_sequence": metadata["generated_sequence"],
        "frames": int(metadata["num_frames"]),
        "cross_seam_events": int(metadata["cross_seam_events"]),
        "bbox_projection_failures": int(metadata["bbox_projection_failures"]),
        "bbox_convergence_failures": int(metadata["bbox_convergence_failures"]),
        "bbox_refined_frames": int(metadata.get("bbox_refined_frames", 0)),
        "bbox_corner_refined_frames": int(metadata.get("bbox_corner_refined_frames", 0)),
        "bbox_ellipse_refined_frames": int(metadata.get("bbox_ellipse_refined_frames", 0)),
        "bbox_area_reduction_sum": sum(
            float(frame.get("bbox_area_reduction", 0.0))
            for frame in metadata.get("frames", ())
        ),
        "center_error_sum": (
            0.0 if metadata["mean_center_error_px"] is None
            else float(metadata["mean_center_error_px"]) * center_count
        ),
        "center_error_count": center_count,
        "max_center_error_px": metadata["max_center_error_px"],
        "center_warning_frames": int(metadata.get("center_warning_frames", 0)),
        "center_warning_samples": warning_samples,
        "resumed": resumed,
    }


def _print_target_warnings(result: Mapping[str, Any], threshold: float) -> None:
    for row in result["targets"]:
        count = int(row["center_warning_frames"])
        if not count:
            continue
        for sample in row["center_warning_samples"]:
            print(
                f"WARNING: {row['domain']}/{row['generated_sequence']} "
                f"frame {sample['frame_id']} center_error="
                f"{sample['center_error_px']:.6f}px > {threshold:.3f}px",
                flush=True,
            )
        remaining = count - len(row["center_warning_samples"])
        if remaining > 0:
            print(
                f"WARNING: {row['domain']}/{row['generated_sequence']} has "
                f"{remaining} additional center-error warning frames",
                flush=True,
            )


def _process_source_sequence(job: Tuple[str, str, BuildConfig]) -> Dict[str, Any]:
    domain, source_sequence, config = job
    input_root = Path(config.input_root)
    output_root = Path(config.output_root)
    dataset_root = input_root.parent
    split = input_root.name
    tasks = tuple(
        _load_sequence_tasks(
            dataset_root,
            split,
            domain,
            source_sequence,
            check_files=True,
            strict_frame_count=True,
        )
    )
    plans = tuple(build_target_plan(task) for task in tasks)
    result_rows = []
    plans_to_generate = []

    for plan in plans:
        existing = _output_is_complete(output_root, domain, plan.generated_sequence)
        if existing is not None and config.resume:
            result_rows.append(_summary_from_metadata(existing, resumed=True))
            if config.visualization_root:
                _write_visualizations(
                    plan,
                    output_root / domain / "sequences" / plan.generated_sequence,
                    Path(config.visualization_root),
                    config.visualization_count,
                )
            continue
        final_annotation = output_root / domain / "annotations" / plan.generated_sequence
        final_sequence = output_root / domain / "sequences" / plan.generated_sequence
        if (final_annotation.exists() or final_sequence.exists()) and not config.overwrite:
            raise FileExistsError(
                f"Output exists for {domain}/{plan.generated_sequence}; use --resume or --overwrite"
            )
        if config.overwrite:
            _safe_remove_output(final_annotation, output_root)
            _safe_remove_output(final_sequence, output_root)
        plans_to_generate.append(plan)

    if plans_to_generate:
        process_tag = f"{os.getpid()}"
        stage_annotations = {}
        stage_sequences = {}
        try:
            for plan in plans_to_generate:
                domain_root = output_root / domain
                (domain_root / "annotations").mkdir(parents=True, exist_ok=True)
                (domain_root / "sequences").mkdir(parents=True, exist_ok=True)
                stage_annotation = domain_root / "annotations" / f".{plan.generated_sequence}.tmp-{process_tag}"
                stage_sequence = domain_root / "sequences" / f".{plan.generated_sequence}.tmp-{process_tag}"
                _safe_remove_output(stage_annotation, output_root)
                _safe_remove_output(stage_sequence, output_root)
                stage_sequence.mkdir(parents=True)
                _write_annotations(plan, stage_annotation, config.center_warning_threshold)
                stage_annotations[plan.generated_sequence] = stage_annotation
                stage_sequences[plan.generated_sequence] = stage_sequence

            max_frames = max(len(plan.frames) for plan in plans_to_generate)
            for frame_id in range(1, max_frames + 1):
                active = [plan for plan in plans_to_generate if frame_id <= len(plan.frames)]
                if not active:
                    continue
                source_path = active[0].task.frames[frame_id - 1]
                image = cv2.imread(str(source_path), cv2.IMREAD_COLOR)
                if image is None:
                    raise FileNotFoundError(f"Could not decode {source_path}")
                expected_shape = (active[0].task.height, active[0].task.width)
                if image.shape[:2] != expected_shape:
                    raise ValueError(
                        f"{source_path}: got {image.shape[1]}x{image.shape[0]}, "
                        f"expected {expected_shape[1]}x{expected_shape[0]}"
                    )
                for plan in active:
                    frame = plan.frames[frame_id - 1]
                    perspective = render_perspective(image, frame.unwrapped_yaw, frame.pitch)
                    output = stage_sequences[plan.generated_sequence] / f"{frame_id:05d}.jpg"
                    if not cv2.imwrite(
                        str(output),
                        perspective,
                        [cv2.IMWRITE_JPEG_QUALITY, config.jpeg_quality],
                    ):
                        raise OSError(f"Could not write {output}")

            for plan in plans_to_generate:
                stage_annotation = stage_annotations[plan.generated_sequence]
                stage_sequence = stage_sequences[plan.generated_sequence]
                metadata = json.loads(
                    (stage_annotation / "perspective_meta.json").read_text(encoding="utf-8")
                )
                expected = len(plan.frames)
                image_count = sum(path.suffix.lower() == ".jpg" for path in stage_sequence.iterdir())
                gt_count = sum(
                    bool(line)
                    for line in (stage_annotation / "gt.txt").read_text(encoding="utf-8").splitlines()
                )
                if image_count != expected or gt_count != expected:
                    raise RuntimeError(
                        f"{plan.generated_sequence}: incomplete staging output "
                        f"images={image_count}, gt={gt_count}, expected={expected}"
                    )
                final_annotation = output_root / domain / "annotations" / plan.generated_sequence
                final_sequence = output_root / domain / "sequences" / plan.generated_sequence
                stage_sequence.replace(final_sequence)
                stage_annotation.replace(final_annotation)
                if config.visualization_root:
                    _write_visualizations(
                        plan,
                        final_sequence,
                        Path(config.visualization_root),
                        config.visualization_count,
                    )
                result_rows.append(_summary_from_metadata(metadata, resumed=False))
        finally:
            for path in (*stage_annotations.values(), *stage_sequences.values()):
                if path.exists():
                    _safe_remove_output(path, output_root)

    return {
        "domain": domain,
        "source_sequence": source_sequence,
        "targets": sorted(result_rows, key=lambda row: int(row["source_track_id"])),
    }


def _discover_jobs(
    input_root: Path,
    domains: Sequence[str],
    selected_sequences: Sequence[str],
) -> Tuple[Tuple[str, str], ...]:
    selected = set(selected_sequences)
    jobs = []
    matches = set()
    for domain in domains:
        annotation_root = input_root / domain / "annotations"
        sequence_root = input_root / domain / "sequences"
        if not annotation_root.is_dir() or not sequence_root.is_dir():
            raise FileNotFoundError(f"Missing annotations/sequences pair for {domain}")
        annotation_names = {path.name for path in annotation_root.iterdir() if path.is_dir()}
        sequence_names = {path.name for path in sequence_root.iterdir() if path.is_dir()}
        if annotation_names != sequence_names:
            raise ValueError(
                f"{domain}: annotation/sequence mismatch, "
                f"annotations-only={sorted(annotation_names - sequence_names)[:5]}, "
                f"sequences-only={sorted(sequence_names - annotation_names)[:5]}"
            )
        for name in sorted(annotation_names):
            if selected and name not in selected:
                continue
            jobs.append((domain, name))
            matches.add(name)
    missing = selected - matches
    if missing:
        raise ValueError(f"Selected source sequences were not found: {sorted(missing)}")
    return tuple(jobs)


def _validate_output(
    output_root: Path,
    expected_rows: Sequence[Mapping[str, Any]],
    domains: Sequence[str],
    allow_unselected_outputs: bool = False,
) -> Dict[str, Any]:
    expected_names: Dict[str, set[str]] = {domain: set() for domain in domains}
    for row in expected_rows:
        expected_names[str(row["domain"])].add(str(row["generated_sequence"]))
    actual_names: Dict[str, set[str]] = {}
    for domain in domains:
        annotation_root = output_root / domain / "annotations"
        sequence_root = output_root / domain / "sequences"
        annotations = {
            path.name for path in annotation_root.iterdir()
            if path.is_dir() and not path.name.startswith(".")
        } if annotation_root.is_dir() else set()
        sequences = {
            path.name for path in sequence_root.iterdir()
            if path.is_dir() and not path.name.startswith(".")
        } if sequence_root.is_dir() else set()
        if annotations != sequences:
            raise ValueError(
                f"{domain}: generated annotations/sequences mismatch, "
                f"annotations-only={sorted(annotations - sequences)[:5]}, "
                f"sequences-only={sorted(sequences - annotations)[:5]}"
            )
        actual_names[domain] = annotations
        missing = expected_names[domain] - annotations
        extra = annotations - expected_names[domain]
        if missing or (extra and not allow_unselected_outputs):
            raise ValueError(
                f"{domain}: output task mismatch, missing={sorted(missing)[:10]}, "
                f"extra={sorted(extra)[:10]}"
            )
    return {
        domain: {
            "expected_tasks": len(expected_names[domain]),
            "actual_selected_tasks": len(actual_names[domain] & expected_names[domain]),
            "unselected_existing_tasks": len(actual_names[domain] - expected_names[domain]),
        }
        for domain in domains
    }


def _aggregate(rows: Sequence[Mapping[str, Any]], domains: Sequence[str]) -> Dict[str, Any]:
    center_count = sum(int(row["center_error_count"]) for row in rows)
    center_sum = sum(float(row["center_error_sum"]) for row in rows)
    max_values = [
        float(row["max_center_error_px"])
        for row in rows
        if row["max_center_error_px"] is not None
    ]
    per_domain = {
        domain: {
            "tracking_tasks": sum(row["domain"] == domain for row in rows),
            "frames": sum(int(row["frames"]) for row in rows if row["domain"] == domain),
        }
        for domain in domains
    }
    return {
        "per_domain": per_domain,
        "total_tracking_tasks": len(rows),
        "total_frames": sum(int(row["frames"]) for row in rows),
        "cross_seam_events": sum(int(row["cross_seam_events"]) for row in rows),
        "bbox_projection_failures": sum(int(row["bbox_projection_failures"]) for row in rows),
        "bbox_convergence_failures": sum(int(row["bbox_convergence_failures"]) for row in rows),
        "bbox_refined_frames": sum(int(row.get("bbox_refined_frames", 0)) for row in rows),
        "bbox_corner_refined_frames": sum(
            int(row.get("bbox_corner_refined_frames", 0)) for row in rows
        ),
        "bbox_ellipse_refined_frames": sum(
            int(row.get("bbox_ellipse_refined_frames", 0)) for row in rows
        ),
        "mean_bbox_area_reduction": (
            sum(float(row.get("bbox_area_reduction_sum", 0.0)) for row in rows)
            / sum(int(row["frames"]) for row in rows)
            if rows else 0.0
        ),
        "center_warning_frames": sum(int(row["center_warning_frames"]) for row in rows),
        "mean_center_error_px": center_sum / center_count if center_count else None,
        "max_center_error_px": max(max_values) if max_values else None,
        "resumed_tasks": sum(bool(row["resumed"]) for row in rows),
    }


def _print_summary(
    summary: Mapping[str, Any],
    domains: Sequence[str],
    center_warning_threshold: float,
) -> None:
    print("Generation summary:")
    for domain in domains:
        values = summary["per_domain"][domain]
        print(
            f"  {domain} tracking tasks: {values['tracking_tasks']} "
            f"(frames: {values['frames']})"
        )
    print(f"  total tracking tasks: {summary['total_tracking_tasks']}")
    print(f"  total frames: {summary['total_frames']}")
    print(f"  cross-seam events: {summary['cross_seam_events']}")
    print(f"  bbox projection failures: {summary['bbox_projection_failures']}")
    print(f"  bbox convergence failures: {summary['bbox_convergence_failures']}")
    print(f"  bbox refined frames: {summary.get('bbox_refined_frames', 0)}")
    print(f"  corner-refined frames: {summary.get('bbox_corner_refined_frames', 0)}")
    print(f"  ellipse-refined frames: {summary.get('bbox_ellipse_refined_frames', 0)}")
    print(
        "  mean bbox area reduction: "
        f"{100.0 * float(summary.get('mean_bbox_area_reduction', 0.0)):.4f}%"
    )
    print(
        f"  center warning frames (> {center_warning_threshold:.1f}px): "
        f"{summary['center_warning_frames']}"
    )
    print(f"  mean center error: {summary['mean_center_error_px']:.6f}px")
    print(f"  max center error: {summary['max_center_error_px']:.6f}px")
    print(f"  resumed tasks: {summary['resumed_tasks']}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input-root",
        type=Path,
        default=ROOT / "data/final_V2/test_ERP",
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        default=ROOT / "data/final_V2/test_Perspective",
    )
    parser.add_argument("--domains", nargs="+", choices=DOMAINS, default=list(DOMAINS))
    parser.add_argument(
        "--sequence",
        action="append",
        default=[],
        help="Only process this source sequence name; repeat to select multiple.",
    )
    parser.add_argument("--workers", type=int, default=min(32, os.cpu_count() or 1))
    parser.add_argument("--jpeg-quality", type=int, default=95)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--visualization-dir", type=Path)
    parser.add_argument("--visualization-count", type=int, default=10)
    parser.add_argument("--center-warning-threshold", type=float, default=CENTER_WARNING_THRESHOLD_PX)
    parser.add_argument("--expected-tasks", type=int, default=EXPECTED_TASKS)
    args = parser.parse_args()

    if args.workers <= 0:
        parser.error("--workers must be positive")
    if not 1 <= args.jpeg_quality <= 100:
        parser.error("--jpeg-quality must be in [1, 100]")
    if args.visualization_count < 10 and args.visualization_dir is not None:
        parser.error("--visualization-count must be at least 10 when visualizations are requested")
    if args.center_warning_threshold < 0:
        parser.error("--center-warning-threshold must be non-negative")
    if args.resume and args.overwrite:
        parser.error("--resume and --overwrite are mutually exclusive")

    input_root = args.input_root.resolve()
    output_root = args.output_root.resolve()
    if input_root == output_root:
        parser.error("Input and output roots must be different")
    if input_root in output_root.parents:
        parser.error("Output root must not be nested inside the input root")
    jobs = _discover_jobs(input_root, args.domains, args.sequence)
    output_root.mkdir(parents=True, exist_ok=True)
    config = BuildConfig(
        input_root=str(input_root),
        output_root=str(output_root),
        visualization_root=(
            None if args.visualization_dir is None else str(args.visualization_dir.resolve())
        ),
        visualization_count=args.visualization_count,
        jpeg_quality=args.jpeg_quality,
        resume=args.resume,
        overwrite=args.overwrite,
        center_warning_threshold=args.center_warning_threshold,
    )
    work = [(domain, sequence, config) for domain, sequence in jobs]
    source_results = []
    if args.workers == 1:
        for index, item in enumerate(work, start=1):
            result = _process_source_sequence(item)
            source_results.append(result)
            _print_target_warnings(result, args.center_warning_threshold)
            print(
                f"[{index}/{len(work)}] {result['domain']}/{result['source_sequence']}: "
                f"{len(result['targets'])} targets",
                flush=True,
            )
    else:
        with ProcessPoolExecutor(max_workers=args.workers) as executor:
            futures = {executor.submit(_process_source_sequence, item): item[:2] for item in work}
            for index, future in enumerate(as_completed(futures), start=1):
                domain, sequence = futures[future]
                result = future.result()
                source_results.append(result)
                _print_target_warnings(result, args.center_warning_threshold)
                print(
                    f"[{index}/{len(work)}] {domain}/{sequence}: "
                    f"{len(result['targets'])} targets",
                    flush=True,
                )

    rows = sorted(
        (row for result in source_results for row in result["targets"]),
        key=lambda row: (DOMAINS.index(str(row["domain"])), str(row["source_sequence"]), int(row["source_track_id"])),
    )
    output_validation = _validate_output(
        output_root,
        rows,
        args.domains,
        allow_unselected_outputs=bool(args.sequence),
    )
    summary = _aggregate(rows, args.domains)
    summary["input_root"] = str(input_root)
    summary["output_root"] = str(output_root)
    summary["projection"] = {
        "type": "rectilinear",
        "camera_mode": "gt_target_centric",
        "hfov_deg": HFOV_DEG,
        "vfov_deg": VFOV_DEG,
        "width": OUTPUT_WIDTH,
        "height": OUTPUT_HEIGHT,
        "boundary_samples_per_edge": list(BOUNDARY_SAMPLES),
        "bbox_convergence_threshold_px": CONVERGENCE_THRESHOLD_PX,
        "bbox_projection_strategy": BBOX_PROJECTION_STRATEGY,
        "corner_refinement_padding_px": CORNER_REFINEMENT_PADDING_PX,
        "min_corner_dimension_ratio": MIN_CORNER_DIMENSION_RATIO,
        "min_corner_area_ratio": MIN_CORNER_AREA_RATIO,
        "ellipse_boundary_samples": list(ELLIPSE_BOUNDARY_SAMPLES),
        "ellipse_refinement_padding_px": ELLIPSE_REFINEMENT_PADDING_PX,
        "min_ellipse_dimension_ratio": MIN_ELLIPSE_DIMENSION_RATIO,
        "min_ellipse_area_ratio": MIN_ELLIPSE_AREA_RATIO,
        "max_ellipse_area_ratio": MAX_ELLIPSE_AREA_RATIO,
        "center_warning_threshold_px": args.center_warning_threshold,
    }
    summary["output_validation"] = output_validation
    summary["source_sequences_processed"] = len(source_results)
    summary["selected_domains"] = list(args.domains)
    summary["selected_source_sequences"] = list(args.sequence)
    if args.sequence:
        selection_label = "__".join(
            re.sub(r"[^A-Za-z0-9_.-]+", "_", value)
            for value in args.sequence
        )[:180]
        summary_path = output_root / f"generation_summary.selected.{selection_label}.json"
        mapping_path = output_root / f"sequence_mapping.selected.{selection_label}.json"
    else:
        summary_path = output_root / "generation_summary.json"
        mapping_path = output_root / "sequence_mapping.json"
    _write_json(summary_path, summary)
    _write_json(
        mapping_path,
        {
            "mappings": [
                {
                    "domain": row["domain"],
                    "source_sequence": row["source_sequence"],
                    "source_track_id": row["source_track_id"],
                    "generated_sequence": row["generated_sequence"],
                    "num_frames": row["frames"],
                }
                for row in rows
            ]
        },
    )
    _print_summary(summary, args.domains, args.center_warning_threshold)

    full_default_run = set(args.domains) == set(DOMAINS) and not args.sequence
    if full_default_run and summary["total_tracking_tasks"] != args.expected_tasks:
        per_domain = {
            domain: output_validation[domain]
            for domain in args.domains
        }
        print(
            f"ERROR: expected {args.expected_tasks} tasks but generated "
            f"{summary['total_tracking_tasks']}; per-domain differences={per_domain}",
            file=sys.stderr,
        )
        raise SystemExit(1)


if __name__ == "__main__":
    main()
