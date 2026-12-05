"""PanoUAV training samples using ordinary planar boxes and unmodified frames."""

from dataclasses import dataclass, asdict
import hashlib
from itertools import islice
import json
from pathlib import Path
from typing import Dict, Iterable, Iterator, Optional, Sequence, Tuple

import numpy as np
from PIL import Image

from .benchmark import TrackingTask, iter_final_tasks
from .native_protocol import annotation_box, frame_annotation_box


@dataclass(frozen=True)
class CropSupervision:
    image: np.ndarray
    crop_origin: Tuple[float, float]
    target_bbox: Tuple[float, float, float, float]
    target_segments: tuple


def _planar_crop(image, bbox, center, crop_width, crop_height):
    """Optional debug crop with zero padding, never a periodic image canvas."""
    x, y, w, h = bbox
    cx, cy = center or (x + w / 2, y + h / 2)
    left, top = int(np.floor(cx - crop_width / 2)), int(np.floor(cy - crop_height / 2))
    result = np.zeros((crop_height, crop_width, *image.shape[2:]), dtype=image.dtype)
    sx, sy = max(left, 0), max(top, 0)
    ex, ey = min(left + crop_width, image.shape[1]), min(top + crop_height, image.shape[0])
    if ex > sx and ey > sy:
        result[sy-top:ey-top, sx-left:ex-left] = image[sy:ey, sx:ex]
    return CropSupervision(result, (float(left), float(top)),
                           (x-left, y-top, w, h), (bbox,))



@dataclass(frozen=True)
class PanoTrainSample:
    task_id: str
    sequence_name: str
    track_id: int
    frame_id: int
    frame_path: Path
    template_path: Path
    template_frame_id: int
    template_bbox: Tuple[float, float, float, float]
    template_segments: Tuple[Tuple[float, float, float, float], ...]
    gt_bbox: Tuple[float, float, float, float]
    gt_segments: Tuple[Tuple[float, float, float, float], ...]
    caption: str
    category: str
    seam: bool

    def manifest_dict(self) -> Dict[str, object]:
        value = asdict(self)
        value["frame_path"] = str(self.frame_path)
        value["template_path"] = str(self.template_path)
        return value


class PanoTrainDataset:
    """Lazy target-frame samples with planar training annotations."""

    def __init__(
        self,
        tasks: Sequence[TrackingTask],
        crop_size: Tuple[int, int] = (512, 512),
        include_init: bool = True,
        max_frames_per_task: Optional[int] = None,
    ):
        self.tasks = tuple(tasks)
        self.crop_width, self.crop_height = crop_size
        self.include_init = include_init
        self.max_frames_per_task = max_frames_per_task

    def __len__(self) -> int:
        total = 0
        for task in self.tasks:
            frame_ids = range(task.init_frame if self.include_init else task.init_frame + 1, len(task.frames) + 1)
            valid = sum(task.ground_truth[index - 1].is_present for index in frame_ids)
            total += min(valid, self.max_frames_per_task) if self.max_frames_per_task else valid
        return total

    def __iter__(self) -> Iterator[PanoTrainSample]:
        for task in self.tasks:
            frame_ids = [
                index for index in range(task.init_frame if self.include_init else task.init_frame + 1, len(task.frames) + 1)
                if task.ground_truth[index - 1].is_present
            ]
            if self.max_frames_per_task:
                frame_ids = frame_ids[: self.max_frames_per_task]
            template = task.frames[task.init_frame - 1]
            template_frame = task.ground_truth[task.init_frame - 1]
            template_bbox = frame_annotation_box(template_frame)
            template_segments = (template_bbox,)
            for frame_id in frame_ids:
                frame = task.ground_truth[frame_id - 1]
                bbox = frame_annotation_box(frame)
                yield PanoTrainSample(
                    task_id=task.task_id,
                    sequence_name=task.sequence_name,
                    track_id=task.track_id,
                    frame_id=frame_id,
                    frame_path=task.frames[frame_id - 1],
                    template_path=template,
                    template_frame_id=task.init_frame,
                    template_bbox=template_bbox,
                    template_segments=template_segments,
                    gt_bbox=bbox,
                    gt_segments=(bbox,),
                    caption=task.caption,
                    category=task.category,
                    seam=frame.crosses_seam,
                )

    def crop(self, sample: PanoTrainSample, center=None) -> CropSupervision:
        with Image.open(sample.frame_path) as image:
            array = np.asarray(image.convert("RGB"))
        return _planar_crop(array, sample.gt_bbox, center, self.crop_width, self.crop_height)

    def template_crop(self, sample: PanoTrainSample, center=None) -> CropSupervision:
        with Image.open(sample.template_path) as image:
            array = np.asarray(image.convert("RGB"))
        return _planar_crop(array, sample.template_bbox, center, self.crop_width, self.crop_height)


def final_tasks(
    root: Path,
    split: str,
    check_files: bool = True,
    strict_frame_count: bool = False,
    max_tasks: Optional[int] = None,
) -> Tuple[TrackingTask, ...]:
    """Load the actual ``data/final/<split>/<domain>`` hierarchy."""

    if max_tasks is not None and max_tasks <= 0:
        raise ValueError("max_tasks must be positive")
    tasks = iter_final_tasks(
        Path(root),
        split,
        check_files=check_files,
        strict_frame_count=strict_frame_count,
    )
    return tuple(islice(tasks, max_tasks)) if max_tasks is not None else tuple(tasks)


def dataset_signature(tasks: Sequence[TrackingTask]) -> str:
    """Return a stable identity for resume files tied to one task selection.

    Coordinates and frame metadata are included so predictions made before a
    resolution normalization cannot be resumed against the rewritten dataset.
    """

    digest = hashlib.sha256()
    frame_metadata: Dict[Path, Tuple[int, int]] = {}
    for task in tasks:
        ground_truth = [
            [
                frame.frame_id,
                [[*segment.xywh, segment.visible] for segment in frame.segments],
            ]
            for frame in task.ground_truth
        ]
        frames = []
        for frame in task.frames:
            if frame not in frame_metadata:
                stat = frame.stat()
                frame_metadata[frame] = (stat.st_size, stat.st_mtime_ns)
            frames.append([frame.name, *frame_metadata[frame]])
        record = [
            task.task_id,
            task.width,
            task.height,
            task.init_frame,
            list(task.init_bbox),
            task.caption,
            frames,
            ground_truth,
        ]
        digest.update(json.dumps(record, ensure_ascii=False, separators=(",", ":")).encode("utf-8"))
        digest.update(b"\n")
    return digest.hexdigest()


def write_split_manifest(
    root: Path,
    split: str,
    output: Path,
    check_files: bool = True,
    strict_frame_count: bool = False,
    include_ground_truth: bool = True,
    mode: str = "vision",
) -> Dict[str, int]:
    """Write a prompt/GT manifest consumed by isolated model environments."""

    if mode not in ("vision", "language", "vl"):
        raise ValueError(f"Unknown benchmark mode: {mode!r}")
    tasks = final_tasks(
        root,
        split,
        check_files=check_files,
        strict_frame_count=strict_frame_count,
    )
    rows = []
    task_frame_count = 0
    for task in tasks:
        task_frame_count += len(task.frames)
        row = {
            "task_id": task.task_id,
            "split": task.split,
            "domain": task.domain,
            "sequence_name": task.sequence_name,
            "track_id": task.track_id,
            "category": task.category,
            "caption": task.caption,
            "init_frame": task.init_frame,
            "init_bbox": list(annotation_box(task.init_bbox, task.width, task.height)) if mode != "language" else None,
            "width": task.width,
            "height": task.height,
            "projection": task.projection,
            "frames": [str(path) for path in task.frames],
        }
        if include_ground_truth:
            row["ground_truth"] = [
                {
                    "frame_id": frame.frame_id,
                    "segments": [list(segment.xywh) for segment in frame.segments],
                    "visible": [segment.visible for segment in frame.segments],
                }
                for frame in task.ground_truth
            ]
        rows.append(row)
    payload = {
        "schema_version": 3,
        "data_root": str(Path(root).resolve()),
        "split": split,
        "mode": mode,
        "ground_truth_available": include_ground_truth,
        "tasks": rows,
    }
    Path(output).parent.mkdir(parents=True, exist_ok=True)
    Path(output).write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n")
    return {"tasks": len(tasks), "task_frames": task_frame_count}
