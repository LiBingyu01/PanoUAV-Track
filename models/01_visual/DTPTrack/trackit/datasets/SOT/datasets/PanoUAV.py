import os
from itertools import islice

from trackit.datasets.common.seed import BaseSeed


class PanoUAV_Seed(BaseSeed):
    """PanoUAV planar annotations and original frames for the native Trackit pipeline."""

    def __init__(self, root_path=None, data_split="train"):
        root_path = root_path or os.environ.get("PANO_UAV_DATA_ROOT")
        if not root_path:
            raise ValueError("Set PANO_UAV_DATA_ROOT or pass root_path for PanoUAV")
        max_tasks = os.environ.get("PANO_UAV_MAX_TASKS")
        if max_tasks and int(max_tasks) <= 0:
            raise ValueError("PANO_UAV_MAX_TASKS must be positive")
        min_visible_frames = os.environ.get("PANO_UAV_MIN_VISIBLE_FRAMES")
        if min_visible_frames and int(min_visible_frames) <= 0:
            raise ValueError("PANO_UAV_MIN_VISIBLE_FRAMES must be positive")
        cache_flags = (
            f"root={os.path.realpath(root_path)}",
            f"max_tasks={max_tasks or 'all'}",
            f"min_visible_frames={min_visible_frames or 'all'}",
            "source_planar_v1",
        )
        super().__init__(
            "PanoUAV",
            root_path,
            data_split,
            ("train", "val", "test"),
            extra_flags=cache_flags,
            version=2,
        )

    def construct(self, constructor):
        from pano_track.benchmark import iter_final_tasks
        from pano_track.native_protocol import frame_annotation_box

        split = self.data_split[0]
        max_tasks = os.environ.get("PANO_UAV_MAX_TASKS")
        min_visible_frames = int(os.environ.get("PANO_UAV_MIN_VISIBLE_FRAMES", "0"))
        task_iterator = iter_final_tasks(self.root_path, split, check_files=False)
        if max_tasks:
            task_iterator = islice(task_iterator, int(max_tasks))
        tasks = tuple(
            task for task in task_iterator
            if sum(frame.is_present for frame in task.ground_truth) >= min_visible_frames
        )
        constructor.set_total_number_of_sequences(len(tasks))
        constructor.set_bounding_box_format("XYXY")
        for task in tasks:
            sequence_name = task.task_id.replace("/", "__")
            with constructor.new_sequence() as sequence:
                sequence.set_name(sequence_name)
                sequence.set_object_attribute("nature language description", task.caption)
                for frame_path, frame_gt in zip(task.frames, task.ground_truth):
                    with sequence.new_frame() as frame:
                        frame.set_path(str(frame_path), image_size=(task.width, task.height))
                        if frame_gt.is_present:
                            x, y, width, height = frame_annotation_box(frame_gt)
                            frame.set_bounding_box(
                                (x, y, x + width, y + height),
                                validity=True,
                            )
                        else:
                            frame.set_bounding_box((0.0, 0.0, 0.0, 0.0), validity=False)
