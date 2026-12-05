"""Project-side adapters for heterogeneous PanoUAV trackers.

The adapter layer deliberately does not import or modify an upstream model at
module import time. Each model environment supplies a small ``tracker_factory``
that constructs the native tracker with its original configuration and
checkpoint. This module owns only prompt conversion, full-frame dispatch, output
normalization, and the common ``predict(task)`` contract.
"""

from dataclasses import dataclass
import inspect
import time
import os
from pathlib import Path
from typing import Any, Callable, Dict, Mapping, Optional, Sequence, Tuple

import numpy as np
from PIL import Image

from ..experiment import InferenceTask
from ..model_interfaces import (
    FrameTrackerSession,
    ModelSpec,
    Prediction,
    PromptMode,
    InterfaceError,
    normalize_prediction,
)
from ..native_protocol import annotation_box, clip_box, envelope


class AdapterConfigurationError(RuntimeError):
    """Raised when an upstream environment has not supplied its native hook."""


class UnsupportedAdapterMode(AdapterConfigurationError):
    pass


TrackerFactory = Callable[..., Any]


@dataclass(frozen=True)
class AdapterContext:
    """Stable context passed to a model-specific native factory."""

    model: str
    mode: str
    root: Path
    repo: Path
    checkpoints: Path
    checkpoint_manifest: Mapping[str, Any]
    default_variant: Optional[str]
    config: Mapping[str, Any] = None  # type: ignore[assignment]

    def __post_init__(self) -> None:
        if self.config is None:
            object.__setattr__(self, "config", {})


def _call_factory(factory: TrackerFactory, context: AdapterContext, task: InferenceTask) -> Any:
    """Call factories with the most useful supported signature.

    Factories in an isolated upstream environment commonly use one of
    ``factory(context, task)``, ``factory(context)``, or ``factory()``. We use
    signature binding instead of catching arbitrary TypeErrors from inside a
    model constructor, so real model errors are not hidden.
    """

    candidates = ((context, task), (context,), ())
    try:
        signature = inspect.signature(factory)
    except (TypeError, ValueError):
        return factory(context, task)
    for args in candidates:
        try:
            signature.bind(*args)
        except TypeError:
            continue
        return factory(*args)
    raise AdapterConfigurationError(
        f"Native factory {factory!r} must accept (context, task), (context), or ()"
    )


def _read_rgb(path: Path) -> np.ndarray:
    # A renamed backing directory can briefly return ENOENT through an ERP
    # sequence symlink on shared storage. Retry the same frame; never skip it
    # or substitute another image, and still fail for persistent missing data.
    for attempt in range(4):
        try:
            with Image.open(path) as image:
                return np.asarray(image.convert("RGB"))
        except FileNotFoundError:
            if attempt == 3:
                raise
            time.sleep(0.25 * 2**attempt)


def _clip_prediction(value: Prediction, width: int, height: int) -> Optional[Prediction]:
    bbox = clip_box(value.bbox, width, height)
    if bbox is None:
        return None
    return Prediction(bbox=bbox, score=value.score, segments=(bbox,))


def _prediction_or_none(value: Any, width: int, height: int) -> Optional[Prediction]:
    if value is None:
        return None
    # A foundation predictor may legitimately return an empty mask when it
    # loses the object. Keep that frame as a missing prediction so the common
    # evaluator counts it as a failure instead of crashing on an empty union.
    if isinstance(value, Mapping):
        segments = value.get("segments")
        if segments is not None and len(segments) == 0 and value.get("bbox") is None:
            return None
    if isinstance(value, Prediction):
        return _clip_prediction(value, width, height)
    return _clip_prediction(normalize_prediction(value, image_width=width), width, height)


class FrameTrackerAdapter:
    """Adapter for PyTracking-like and Trackit-wrapped frame trackers.

    ``tracker_factory`` is the only model-specific dependency. It must return
    an object exposing ``initialize(image, info[, sequence_name])`` and
    ``track(image[, info])``. Each call receives the original full ERP frame;
    the upstream tracker owns search cropping, padding, and state updates.
    """

    def __init__(
        self,
        spec: ModelSpec,
        context: AdapterContext,
        tracker_factory: TrackerFactory,
    ) -> None:
        self.spec = spec
        self.context = context
        self.tracker_factory = tracker_factory
        self._cached_tracker = None

    def _session(self, task: InferenceTask) -> Any:
        # OSTrack weights are immutable and the tracker initialize() method
        # resets all target state. Reuse one model per worker to avoid loading
        # the 370 MB checkpoint once per target; targets remain sequential and
        # isolated within each worker.
        if os.environ.get("REUSE_TRACKER", "0") == "1" and self.context.model == "OSTrack":
            if self._cached_tracker is None:
                self._cached_tracker = _call_factory(self.tracker_factory, self.context, task)
            tracker = self._cached_tracker
        else:
            tracker = _call_factory(self.tracker_factory, self.context, task)
        mode = PromptMode(self.context.mode)
        return FrameTrackerSession(self.spec, tracker, mode)

    def predict(self, task: InferenceTask, split: str = "test") -> Tuple[Sequence[Any], float]:
        if task.init_bbox is None and self.context.mode != "language":
            raise AdapterConfigurationError(
                f"{self.spec.name}/{self.context.mode} requires an initialization bbox"
            )
        session = self._session(task)
        predictions: list = [None] * len(task.frames)
        elapsed = 0.0
        first = _read_rgb(task.frames[task.init_frame - 1])
        start = time.perf_counter()
        init_prediction = session.initialize(first, task)
        elapsed += time.perf_counter() - start
        if init_prediction is None and task.init_bbox is not None:
            init_prediction = Prediction(
                annotation_box(task.init_bbox, task.width, task.height),
            )
        predictions[task.init_frame - 1] = (
            _prediction_or_none(init_prediction, task.width, task.height)
            if init_prediction is not None else None
        )
        for frame_index in range(task.init_frame, len(task.frames)):
            frame = _read_rgb(task.frames[frame_index])
            start = time.perf_counter()
            output = session.track(frame)
            elapsed += time.perf_counter() - start
            predictions[frame_index] = _prediction_or_none(output, task.width, task.height)
        return predictions, elapsed

    def train_epoch(self, dataset: Any, epoch: int) -> Mapping[str, float]:
        raise AdapterConfigurationError(
            f"{self.spec.name} adapter is inference-only; use the upstream native training command "
            "with the planar PanoUAV dataset reader for training"
        )

    def save_checkpoint(self, path: Path, epoch: int, val_metrics: Mapping[str, Any]) -> None:
        raise AdapterConfigurationError(
            f"{self.spec.name} native checkpoint ownership remains in its upstream environment"
        )

    def load_checkpoint(self, path: Path) -> None:
        raise AdapterConfigurationError(
            f"{self.spec.name} tracker_factory must load the native checkpoint"
        )


class SequenceTrackerAdapter:
    """Adapter for sequence-level tracking APIs."""

    def __init__(self, spec: ModelSpec, context: AdapterContext, factory: TrackerFactory) -> None:
        self.spec = spec
        self.context = context
        self.factory = factory

    def predict(self, task: InferenceTask, split: str = "test") -> Tuple[Sequence[Any], float]:
        runner = _call_factory(self.factory, self.context, task)
        start = time.perf_counter()
        if hasattr(runner, "predict_task"):
            output = runner.predict_task(task)
        elif hasattr(runner, "predict"):
            output = runner.predict(task)
        elif hasattr(runner, "track_on_video"):
            output = runner.track_on_video(task)
        else:
            raise AdapterConfigurationError(
                f"{self.spec.name} sequence factory must return predict_task(), predict(), or track_on_video()"
            )
        elapsed = time.perf_counter() - start
        if isinstance(output, tuple) and len(output) == 2 and isinstance(output[1], (int, float)):
            output, elapsed = output
        if isinstance(output, Mapping):
            output = output.get("predictions", output.get("boxes", output.get("target_bbox")))
        if output is None:
            raise AdapterConfigurationError(f"{self.spec.name} sequence predictor returned no boxes")
        predictions = [
            _prediction_or_none(value, task.width, task.height) if value is not None else None
            for value in output
        ]
        if len(predictions) == len(task.frames) - task.init_frame + 1:
            predictions = [None] * (task.init_frame - 1) + predictions
        if len(predictions) != len(task.frames):
            raise AdapterConfigurationError(
                f"{self.spec.name} returned {len(predictions)} predictions for {len(task.frames)} frames"
            )
        return predictions, float(elapsed)

    def train_epoch(self, dataset: Any, epoch: int) -> Mapping[str, float]:
        raise AdapterConfigurationError(f"{self.spec.name} sequence adapter is inference-only")

    def save_checkpoint(self, path: Path, epoch: int, val_metrics: Mapping[str, Any]) -> None:
        raise AdapterConfigurationError(f"{self.spec.name} owns checkpoints upstream")

    def load_checkpoint(self, path: Path) -> None:
        raise AdapterConfigurationError(f"{self.spec.name} owns checkpoints upstream")


def _mask_to_segments(mask: Any) -> Tuple[Tuple[float, float, float, float], ...]:
    """One ordinary bounding rectangle over ALL foreground pixels; no seam split."""
    array = np.asarray(mask)
    if array.ndim == 3:
        array = np.any(array, axis=0)
    if array.ndim != 2:
        raise InterfaceError(f"Expected a 2D mask, got shape {array.shape}")
    ys, xs = np.where(array > 0)
    if not len(xs):
        return ()
    return ((float(xs.min()), float(ys.min()),
             float(xs.max() - xs.min() + 1), float(ys.max() - ys.min() + 1)),)


class FoundationVideoAdapter:
    """Inference-only adapter for SAM2/SAM2Long/SAM3 video predictors."""

    def __init__(self, spec: ModelSpec, context: AdapterContext, factory: TrackerFactory) -> None:
        self.spec = spec
        self.context = context
        self.factory = factory

    def predict(self, task: InferenceTask, split: str = "test") -> Tuple[Sequence[Any], float]:
        predictor = _call_factory(self.factory, self.context, task)
        start = time.perf_counter()
        if hasattr(predictor, "predict_task"):
            output = predictor.predict_task(task)
        elif hasattr(predictor, "predict"):
            output = predictor.predict(task)
        else:
            raise AdapterConfigurationError(
                f"{self.spec.name} predictor must expose predict_task() or predict()"
            )
        elapsed = time.perf_counter() - start
        if isinstance(output, tuple) and len(output) == 2 and isinstance(output[1], (int, float)):
            output, elapsed = output
        if isinstance(output, Mapping):
            output = output.get(
                "predictions",
                output.get("boxes", output.get("target_bbox", output.get("masks"))),
            )
        if output is None:
            raise AdapterConfigurationError(f"{self.spec.name} predictor returned no boxes or masks")
        predictions = []
        for value in output:
            if value is None:
                predictions.append(None)
                continue
            if isinstance(value, Mapping) and value.get("mask") is not None and value.get("segments") is None:
                value = dict(value)
                value["segments"] = _mask_to_segments(value["mask"])
                value.pop("mask", None)
            predictions.append(_prediction_or_none(value, task.width, task.height))
        if len(predictions) == len(task.frames) - task.init_frame + 1:
            predictions = [None] * (task.init_frame - 1) + predictions
        if len(predictions) != len(task.frames):
            raise AdapterConfigurationError(
                f"{self.spec.name} returned {len(predictions)} predictions for {len(task.frames)} frames"
            )
        return predictions, float(elapsed)

    def train_epoch(self, dataset: Any, epoch: int) -> Mapping[str, float]:
        raise AdapterConfigurationError(f"{self.spec.name} is inference-only; SAM training is disabled")

    def save_checkpoint(self, path: Path, epoch: int, val_metrics: Mapping[str, Any]) -> None:
        raise AdapterConfigurationError(f"{self.spec.name} is inference-only")

    def load_checkpoint(self, path: Path) -> None:
        raise AdapterConfigurationError(f"{self.spec.name} is inference-only")
