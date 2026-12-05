"""PanoUAV format reader for native planar LTR trainers; images stay unchanged."""

from __future__ import annotations

from collections import OrderedDict
from pathlib import Path
from typing import Any, Dict, Optional, Sequence

import numpy as np
import torch

from .benchmark import TrackingTask, iter_final_tasks
from .native_protocol import frame_annotation_box


class PanoUAVLTRDataset:
    """Duck-typed ``BaseVideoDataset`` for the common LTR samplers."""

    def __init__(
        self,
        root: Path,
        split: str,
        image_loader,
        tasks: Optional[Sequence[TrackingTask]] = None,
        frame_language_description: bool = False,
    ) -> None:
        self.root = Path(root).resolve()
        self.split = split
        self.image_loader = image_loader
        self.frame_language_description = frame_language_description
        self.tasks = tuple(tasks) if tasks is not None else tuple(
            iter_final_tasks(self.root, split, check_files=False, strict_frame_count=False)
        )
        if not self.tasks:
            raise ValueError(f"No PanoUAV tasks found for split {split!r} under {self.root}")
        self.sequence_list = [task.task_id for task in self.tasks]
        self.class_list = sorted({task.category for task in self.tasks})
        self._class_to_sequences = {
            category: [index for index, task in enumerate(self.tasks) if task.category == category]
            for category in self.class_list
        }
        self._annotations = [self._build_annotations(task) for task in self.tasks]

    def _build_annotations(self, task: TrackingTask) -> Dict[str, Any]:
        boxes = []
        visible = []
        for frame_id, frame in enumerate(task.ground_truth):
            present = frame.is_present
            visible.append(present)
            if present:
                boxes.append(frame_annotation_box(frame))
            else:
                boxes.append((0.0, 0.0, 0.0, 0.0))
        bbox = torch.tensor(boxes, dtype=torch.float32)
        valid = (bbox[:, 2] > 0) & (bbox[:, 3] > 0)
        visible_tensor = torch.tensor(visible, dtype=torch.uint8) & valid.to(torch.uint8)
        return {
            "bbox": bbox,
            "valid": valid,
            "visible": visible_tensor,
            "nlp": task.caption,
        }

    def __len__(self) -> int:
        return len(self.tasks)

    def __getitem__(self, index: int):
        return None

    def get_name(self) -> str:
        return f"panouav_{self.split}"

    def get_num_sequences(self) -> int:
        return len(self.tasks)

    def get_num_classes(self) -> int:
        return len(self.class_list)

    def get_class_list(self):
        return self.class_list

    def get_sequences_in_class(self, class_name: str):
        return self._class_to_sequences[class_name]

    def get_class_name(self, seq_id: int) -> str:
        return self.tasks[seq_id].category

    def has_class_info(self) -> bool:
        return True

    def has_occlusion_info(self) -> bool:
        return True

    def has_segmentation_info(self) -> bool:
        return False

    def is_video_sequence(self) -> bool:
        return True

    def is_synthetic_video_dataset(self) -> bool:
        return False

    def is_grounding_sequence(self) -> bool:
        return True

    def is_tracking_sequence(self) -> bool:
        return True

    def is_vl_sequence(self) -> bool:
        return True

    def get_sequence_info(self, seq_id: int) -> Dict[str, Any]:
        annotation = self._annotations[seq_id]
        return {
            key: value.clone() if torch.is_tensor(value) else value
            for key, value in annotation.items()
        }

    def get_sequence_nlp(self, seq_id: int) -> str:
        return self.tasks[seq_id].caption

    def get_path(self, seq_id: int, frame_ids):
        task = self.tasks[seq_id]
        return [str(task.frames[frame_id]) for frame_id in frame_ids]

    def _load_frame(self, task: TrackingTask, frame_id: int) -> np.ndarray:
        image = self.image_loader(str(task.frames[frame_id]))
        if image is None:
            raise OSError(f"Could not load frame {task.frames[frame_id]}")
        array = np.asarray(image)
        if array.ndim != 3 or array.shape[1] != task.width:
            raise ValueError(
                f"Unexpected frame shape {array.shape} for {task.task_id}; expected width={task.width}"
            )
        return array

    def get_frames(self, seq_id: int, frame_ids, anno=None):
        task = self.tasks[seq_id]
        annotation = self.get_sequence_info(seq_id) if anno is None else anno
        frames = [self._load_frame(task, frame_id) for frame_id in frame_ids]
        annotation_frames = {}
        for key, value in annotation.items():
            if key == "nlp":
                annotation_frames[key] = [value for _ in frame_ids]
            else:
                annotation_frames[key] = [value[frame_id, ...].clone() for frame_id in frame_ids]
        metadata = OrderedDict(
            object_class_name=task.category,
            motion_class=None,
            major_class=None,
            root_class=None,
            motion_adverb=None,
            language=task.caption,
            # DUTrack indexes one description per sampled search frame. Other
            # LTR repositories consume a sequence-level string.
            language_description=(
                [task.caption for _ in frame_ids]
                if self.frame_language_description
                else task.caption
            ),
        )
        return frames, annotation_frames, metadata

    def get_annos(self, seq_id: int, frame_ids, anno=None):
        annotation = self.get_sequence_info(seq_id) if anno is None else anno
        result = {}
        for key, value in annotation.items():
            if key == "nlp":
                result[key] = [value for _ in frame_ids]
            else:
                result[key] = [value[frame_id, ...].clone() for frame_id in frame_ids]
        return result
