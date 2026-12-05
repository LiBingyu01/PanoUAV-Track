"""PanoUAV-Track benchmark and model-interface helpers."""

from .benchmark import BoxSegment, FrameGroundTruth, TrackingTask, iter_final_tasks
from .data import load_final_tasks
from .geometry import (
    circular_iou,
    split_circular_bbox,
)
from .metrics import evaluate_task, aggregate_results
from .model_interfaces import PromptMode, get_model_spec, load_model_specs
from .adapters import AdapterContext, build_model_adapter

__all__ = [
    "BoxSegment",
    "FrameGroundTruth",
    "TrackingTask",
    "iter_final_tasks",
    "load_final_tasks",
    "circular_iou",
    "split_circular_bbox",
    "evaluate_task",
    "aggregate_results",
    "PromptMode",
    "get_model_spec",
    "load_model_specs",
    "AdapterContext",
    "build_model_adapter",
]
