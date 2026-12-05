"""Offline seam illustrations only; never imported by model inference/training."""
import math
from typing import Sequence, Tuple
import numpy as np
from pano_track.geometry import canonical_circular_bbox, XYWH

def periodic_bbox_candidates(box: Sequence[float], width: float) -> Tuple[XYWH, XYWH, XYWH]:
    """Return the ``x-W``, ``x`` and ``x+W`` representatives used by 360VOT."""

    x, y, w, h = canonical_circular_bbox(box, width)
    return ((x - width, y, w, h), (x, y, w, h), (x + width, y, w, h))


def choose_periodic_target(box: Sequence[float], width: float, reference_center_x: float) -> Tuple[XYWH, int]:
    """Choose the GT representative nearest to a crop/reference center."""

    candidates = periodic_bbox_candidates(box, width)
    index = min(range(3), key=lambda idx: abs(candidates[idx][0] + candidates[idx][2] / 2.0 - reference_center_x))
    return candidates[index], index - 1


def circular_crop(
    image: np.ndarray,
    center_x: float,
    center_y: float,
    crop_width: int,
    crop_height: int,
) -> Tuple[np.ndarray, Tuple[float, float]]:
    """Extract a fixed-size crop with horizontal modulo indexing and edge y padding."""

    array = np.asarray(image)
    if array.ndim not in (2, 3):
        raise ValueError(f"Expected HxW or HxWxC image, got {array.shape}")
    if crop_width <= 0 or crop_height <= 0:
        raise ValueError("crop dimensions must be positive")
    height, width = array.shape[:2]
    left = float(center_x) - crop_width / 2.0
    top = float(center_y) - crop_height / 2.0
    x0 = math.floor(left)
    y0 = math.floor(top)
    xs = np.arange(x0, x0 + crop_width) % width
    ys = np.arange(y0, y0 + crop_height)
    ys = np.clip(ys, 0, height - 1)
    crop = array[np.ix_(ys, xs)]
    return crop.copy(), (float(x0), float(y0))


def box_in_crop(box: Sequence[float], crop_origin: Tuple[float, float], crop_width: int, crop_height: int, image_width: float) -> XYWH:
    """Map a circular ERP box to a continuous local crop coordinate."""

    left, top = crop_origin
    target, _ = choose_periodic_target(box, image_width, left + crop_width / 2.0)
    x, y, w, h = target
    if y + h < top or y > top + crop_height:
        # Preserve the useful target coordinates; caller may decide whether to skip it.
        pass
    return (x - left, y - top, w, h)

