"""Circular ERP annotation geometry and evaluation distances.

The public representation is ``xywh`` with ``0 <= x < W`` and
``0 < w <= W``.  A box may therefore cross the right ERP seam when
``x + w > W``.  Internally all overlap calculations use one or two
non-wrapping segments, so predictions and annotations are treated symmetrically.
"""

import math
import numpy as np
from typing import Iterable, List, Optional, Sequence, Tuple, Union



XYWH = Tuple[float, float, float, float]
Segment = Tuple[float, float, float, float]


def _as_box(box: Sequence[float]) -> XYWH:
    if len(box) != 4:
        raise ValueError(f"Expected xywh, got {box!r}")
    return tuple(float(value) for value in box)  # type: ignore[return-value]


def _is_single_box(value: object) -> bool:
    if isinstance(value, np.ndarray):
        return value.ndim == 1 and value.size == 4
    return (
        isinstance(value, (tuple, list))
        and len(value) == 4
        and isinstance(value[0], (int, float, np.number))
    )


def canonical_circular_bbox(box: Sequence[float], width: float, height: Optional[float] = None) -> XYWH:
    """Normalize an ERP ``xywh`` box while preserving its horizontal extent."""

    x, y, w, h = _as_box(box)
    if width <= 0 or not math.isfinite(width):
        raise ValueError(f"width must be positive, got {width}")
    if not all(math.isfinite(value) for value in (x, y, w, h)):
        raise ValueError(f"Non-finite circular box: {box!r}")
    if w <= 0 or w > width + 1e-6 or h <= 0:
        raise ValueError(f"Expected 0 < w <= W and h > 0, got {box!r} for W={width}")
    if height is not None and (y < -1e-6 or y + h > height + 1e-6):
        raise ValueError(f"Vertical box outside image: {box!r} for H={height}")
    return (x % width, y, min(float(w), float(width)), h)


def split_circular_bbox(box: Sequence[float], width: float, height: Optional[float] = None) -> Tuple[Segment, ...]:
    """Return the one or two in-image rectangles represented by a circular box."""

    x, y, w, h = canonical_circular_bbox(box, width, height)
    right = x + w
    if right <= width + 1e-7:
        return ((x, y, w, h),)
    return ((x, y, width - x, h), (0.0, y, right - width, h))


def _merge_intervals(intervals: Iterable[Tuple[float, float]]) -> List[Tuple[float, float]]:
    ordered = sorted((float(a), float(b)) for a, b in intervals if b > a + 1e-9)
    merged: List[Tuple[float, float]] = []
    for start, end in ordered:
        if merged and start <= merged[-1][1] + 1e-9:
            merged[-1] = (merged[-1][0], max(merged[-1][1], end))
        else:
            merged.append((start, end))
    return merged


def _planar_segments(
    segments: Iterable[Sequence[float]],
    width: Optional[float] = None,
    height: Optional[float] = None,
) -> Tuple[Segment, ...]:
    """Validate explicit non-wrapping rectangles in the image domain."""

    parts = tuple(_as_box(segment) for segment in segments)
    for part in parts:
        x, y, w, h = part
        if not all(math.isfinite(value) for value in part):
            raise ValueError(f"Non-finite segment: {part!r}")
        if w <= 0 or h <= 0:
            raise ValueError(f"Segment extent must be positive: {part!r}")
        if width is not None and (x < -1e-6 or x >= width + 1e-6 or x + w > width + 1e-6):
            raise ValueError(f"Segment outside [0, W): {part!r} for W={width}")
        if height is not None and (y < -1e-6 or y + h > height + 1e-6):
            raise ValueError(f"Segment outside [0, H): {part!r} for H={height}")
    return parts


def segments_area(
    segments: Iterable[Sequence[float]],
    width: Optional[float] = None,
    height: Optional[float] = None,
) -> float:
    """Area of a rectangle union, including partially overlapping segments."""

    parts = _planar_segments(segments, width, height)
    if not parts:
        return 0.0

    x_edges = sorted({edge for x, _y, w, _h in parts for edge in (x, x + w)})
    area = 0.0
    for left, right in zip(x_edges, x_edges[1:]):
        if right <= left:
            continue
        active_y = [
            (y, y + h)
            for x, y, w, h in parts
            if x < right - 1e-9 and x + w > left + 1e-9
        ]
        covered_y = sum(end - start for start, end in _merge_intervals(active_y))
        area += (right - left) * covered_y
    return area


def _as_segments(
    value: Union[Sequence[float], Iterable[Sequence[float]]],
    width: float,
    height: Optional[float],
) -> Tuple[Segment, ...]:
    if _is_single_box(value):
        return split_circular_bbox(value, width, height)  # type: ignore[arg-type]
    return _planar_segments(value, width, height)  # type: ignore[arg-type]


def circular_intersection_area(
    pred: Union[Sequence[float], Iterable[Sequence[float]]],
    gt: Union[Sequence[float], Iterable[Sequence[float]]],
    width: float,
    height: Optional[float] = None,
) -> float:
    """Intersection area of two circular boxes or segment unions."""

    pred_segments = _as_segments(pred, width, height)
    gt_segments = _as_segments(gt, width, height)
    intersections = []
    for px, py, pw, ph in pred_segments:
        for gx, gy, gw, gh in gt_segments:
            left, right = max(px, gx), min(px + pw, gx + gw)
            top, bottom = max(py, gy), min(py + ph, gy + gh)
            if right > left and bottom > top:
                intersections.append((left, top, right - left, bottom - top))
    # Pairwise intersections can overlap when callers provide overlapping
    # segment unions, so their areas cannot simply be summed.
    return segments_area(intersections, width, height)


def circular_iou(
    pred: Union[Sequence[float], Iterable[Sequence[float]]],
    gt: Union[Sequence[float], Iterable[Sequence[float]]],
    width: float,
    height: Optional[float] = None,
) -> float:
    """IoU on the horizontal periodic domain, supporting seam-crossing inputs."""

    pred_segments = _as_segments(pred, width, height)
    gt_segments = _as_segments(gt, width, height)
    intersection = circular_intersection_area(pred_segments, gt_segments, width, height)
    union = (
        segments_area(pred_segments, width, height)
        + segments_area(gt_segments, width, height)
        - intersection
    )
    return float(intersection / union) if union > 0 else 0.0


def circular_bbox_from_segments(segments: Iterable[Sequence[float]], width: float, height: Optional[float] = None) -> XYWH:
    """Construct the shortest circular bbox containing one or more segments."""

    parts = list(_planar_segments(segments, width, height))
    if not parts:
        raise ValueError("Cannot build a circular bbox from no segments")
    if len(parts) == 1:
        return canonical_circular_bbox(parts[0], width, height)

    x_intervals = _merge_intervals((x, x + w) for x, _y, w, _h in parts)
    gaps = []
    for index, (_start, end) in enumerate(x_intervals):
        next_start = x_intervals[(index + 1) % len(x_intervals)][0]
        if index == len(x_intervals) - 1:
            next_start += width
        gaps.append((next_start - end, next_start % width))
    largest_gap, start = max(gaps, key=lambda item: item[0])
    arc_width = width - largest_gap
    top = min(y for _x, y, _w, _h in parts)
    bottom = max(y + h for _x, y, _w, h in parts)
    return canonical_circular_bbox((start, top, arc_width, bottom - top), width, height)


def circular_center(value: Union[Sequence[float], Iterable[Sequence[float]]], width: float) -> Tuple[float, float]:
    """Return the center of a circular box/segment union in ERP pixels."""

    if _is_single_box(value):
        x, y, w, h = canonical_circular_bbox(value, width)
        return ((x + w / 2.0) % width, y + h / 2.0)
    bbox = circular_bbox_from_segments(value, width)
    x, y, w, h = bbox
    return ((x + w / 2.0) % width, y + h / 2.0)










def periodic_center_delta(pred_x: float, gt_x: float, width: float) -> float:
    """Shortest horizontal pixel distance between two ERP centers."""

    delta = abs(float(pred_x) - float(gt_x)) % width
    return min(delta, width - delta)
