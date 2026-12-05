"""Read target-level tracking tasks from the reviewed PanoUAV-Track tree."""

from dataclasses import dataclass
import csv
import json
from pathlib import Path
from typing import Iterable, Iterator, Optional, Tuple

from .geometry import canonical_circular_bbox, circular_bbox_from_segments


DOMAINS = ("light", "night", "simulation")
SPLITS = ("train", "val", "test")


@dataclass(frozen=True)
class BoxSegment:
    """One in-image segment of a target box in one ERP frame."""

    xywh: Tuple[float, float, float, float]
    visible: bool
    occluded: bool
    wraparound: bool
    segment_index: int


@dataclass(frozen=True)
class FrameGroundTruth:
    frame_id: int
    segments: Tuple[BoxSegment, ...]

    @property
    def is_present(self) -> bool:
        return any(segment.visible for segment in self.segments)

    @property
    def crosses_seam(self) -> bool:
        return sum(segment.visible for segment in self.segments) == 2

    def circular_bbox(self, width: int, height: int) -> Tuple[float, float, float, float]:
        visible = tuple(segment for segment in self.segments if segment.visible)
        if not visible:
            raise ValueError(f"Frame {self.frame_id} has no visible target")
        if len(visible) == 1:
            return canonical_circular_bbox(visible[0].xywh, width, height)
        return circular_bbox_from_segments((segment.xywh for segment in visible), width, height)


@dataclass(frozen=True)
class TrackingTask:
    """A single target trajectory; several tasks may share one frame tuple."""

    split: str
    domain: str
    sequence_name: str
    track_id: int
    category: str
    caption: str
    init_frame: int
    init_bbox: Tuple[float, float, float, float]
    frames: Tuple[Path, ...]
    ground_truth: Tuple[FrameGroundTruth, ...]
    width: int
    height: int
    projection: str
    annotation_dir: Path

    @property
    def task_id(self) -> str:
        return f"{self.domain}/{self.sequence_name}/track-{self.track_id}"

    @property
    def frame_dir(self) -> Path:
        return self.frames[0].parent

    @property
    def init_ground_truth(self) -> FrameGroundTruth:
        return self.ground_truth[self.init_frame - 1]

    @property
    def has_seam_frames(self) -> bool:
        return any(frame.crosses_seam for frame in self.ground_truth)


def _read_split_names(root: Path, split: str, domain: str) -> Tuple[str, ...]:
    path = root / "split" / domain / f"{split}.txt"
    if not path.is_file():
        raise FileNotFoundError(f"Missing split file: {path}")
    names = tuple(line.strip() for line in path.read_text(encoding="utf-8").splitlines() if line.strip())
    if len(names) != len(set(names)):
        raise ValueError(f"Duplicate sequence IDs in {path}")
    return names


def _load_sequence_tasks(
    root: Path, split: str, domain: str, sequence_name: str, check_files: bool,
    strict_frame_count: bool = False,
) -> Iterator[TrackingTask]:
    frame_dir = root / split / domain / "sequences" / sequence_name
    annotation_dir = root / split / domain / "annotations" / sequence_name
    if not frame_dir.is_dir() or not annotation_dir.is_dir():
        raise FileNotFoundError(f"Missing sequence/annotation pair for {domain}/{sequence_name}")

    sequence = json.loads((annotation_dir / "sequence.json").read_text(encoding="utf-8"))
    object_doc = json.loads((annotation_dir / "objects.json").read_text(encoding="utf-8"))
    frame_count = int(sequence["num_frames"])
    frames = tuple(frame_dir / f"{index:05d}.jpg" for index in range(1, frame_count + 1))
    if check_files:
        if strict_frame_count:
            actual_frames = tuple(sorted(
                path for path in frame_dir.iterdir()
                if path.is_file() and path.suffix.lower() in (".jpg", ".jpeg", ".png")
            ))
            if len(actual_frames) != frame_count:
                raise ValueError(
                    f"{sequence_name}: sequence.json num_frames={frame_count} but found "
                    f"{len(actual_frames)} image frames in {frame_dir}"
                )
        missing = next((path for path in frames if not path.is_file()), None)
        if missing is not None:
            raise FileNotFoundError(f"Missing frame: {missing}")

    rows_by_track = {}
    with (annotation_dir / "gt.txt").open(newline="", encoding="utf-8") as handle:
        for row in csv.reader(handle):
            if not row:
                continue
            if len(row) != 10:
                raise ValueError(f"Expected 10 GT columns in {annotation_dir / 'gt.txt'}")
            frame_id, track_id = int(row[0]), int(row[1])
            segment = BoxSegment(
                xywh=tuple(float(value) for value in row[2:6]),
                visible=bool(int(row[6])),
                occluded=bool(int(row[7])),
                wraparound=bool(int(row[8])),
                segment_index=int(row[9]),
            )
            rows_by_track.setdefault(track_id, {}).setdefault(frame_id, []).append(segment)

    for obj in object_doc["objects"]:
        track_id = int(obj["track_id"])
        by_frame = rows_by_track.get(track_id)
        if by_frame is None:
            raise ValueError(f"Track {track_id} missing from {annotation_dir / 'gt.txt'}")
        ground_truth = []
        for frame_id in range(1, frame_count + 1):
            segments = tuple(sorted(by_frame.get(frame_id, ()), key=lambda item: item.segment_index))
            if len(segments) > 2:
                raise ValueError(f"More than two segments in {sequence_name} frame {frame_id} track {track_id}")
            ground_truth.append(FrameGroundTruth(frame_id, segments))
        init_frame = int(obj["init_frame"])
        if not 1 <= init_frame <= frame_count or not ground_truth[init_frame - 1].is_present:
            raise ValueError(f"Invalid initialization for {sequence_name} track {track_id}")
        # The reviewed objects.json is retained for captions/categories, but the
        # canonical initialization box is derived from the actual GT segments.
        # Keep the exact annotation geometry for evaluation and later planar
        # prevents an old one-segment init_bbox from silently dropping pixels.
        init_bbox = ground_truth[init_frame - 1].circular_bbox(
            int(sequence["width"]), int(sequence["height"])
        )
        yield TrackingTask(
            split=split,
            domain=domain,
            sequence_name=sequence_name,
            track_id=track_id,
            category=str(obj["category"]),
            caption=str(obj["caption"]),
            init_frame=init_frame,
            init_bbox=init_bbox,
            frames=frames,
            ground_truth=tuple(ground_truth),
            width=int(sequence["width"]),
            height=int(sequence["height"]),
            projection=str(sequence["projection"]),
            annotation_dir=annotation_dir,
        )


def iter_final_tasks(
    root: Path,
    split: str,
    domains: Optional[Iterable[str]] = None,
    sequence_names: Optional[Iterable[str]] = None,
    check_files: bool = False,
    strict_frame_count: bool = False,
) -> Iterator[TrackingTask]:
    """Yield one task per object from the reviewed split/domain hierarchy."""

    root = Path(root).resolve()
    if split not in SPLITS:
        raise ValueError(f"split must be one of {SPLITS}, got {split!r}")
    selected_domains = tuple(domains) if domains is not None else DOMAINS
    unknown_domains = set(selected_domains) - set(DOMAINS)
    if unknown_domains:
        raise ValueError(f"Unknown domains: {sorted(unknown_domains)}")
    selected_names = set(sequence_names) if sequence_names is not None else None

    for domain in selected_domains:
        for sequence_name in _read_split_names(root, split, domain):
            if selected_names is not None and sequence_name not in selected_names:
                continue
            yield from _load_sequence_tasks(root, split, domain, sequence_name, check_files, strict_frame_count)
