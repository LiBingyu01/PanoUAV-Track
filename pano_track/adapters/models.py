"""Model-specific adapter entry points.

Each public builder preserves the upstream model's own constructor. The
``tracker_factory`` callback is loaded inside that model's isolated Python
environment and receives :class:`AdapterContext`; this repository never
patches the model architecture or checkpoint format.
"""

from pathlib import Path
from typing import Any, Callable, Dict, Mapping, Optional

from ..model_interfaces import get_model_spec
from .base import (
    AdapterConfigurationError,
    AdapterContext,
    FoundationVideoAdapter,
    FrameTrackerAdapter,
    SequenceTrackerAdapter,
    TrackerFactory,
)


DEFAULT_MODES = {
    "DTPTrack": "vision",
    "ORTrack": "vision",
    "OSTrack": "vision",
    "SGLATrack": "vision",
    "LETrack": "vision",
    "ODTrack": "vision",
    "MCITrack": "vision",
    "MambaLCT": "vision",
    "JointNLT": "language",
    "MVLM": "language",
    "DUTrack": "vision",
    "UETrack": "vl",
    "UVLTrack": "vl",
    "SAM2.1": "vision",
    "SAM2Long": "vision",
    "SAM3.1": "vision",
}

SSIA_MODELS = frozenset()


def _context(model: str, context: AdapterContext, mode: Optional[str]) -> AdapterContext:
    if context.config.get("circular_crop"):
        raise AdapterConfigurationError("Circular inference crops were removed; use native full-frame inference")
    selected = mode or context.mode or DEFAULT_MODES[model]
    spec = get_model_spec(model)
    if model in SSIA_MODELS or spec.status == "implementation_required":
        raise AdapterConfigurationError(f"{model} is intentionally excluded from the common adapter registry")
    if selected not in spec.benchmark_modes:
        raise AdapterConfigurationError(
            f"{model} does not support benchmark mode {selected!r}; allowed={spec.benchmark_modes}"
        )
    return AdapterContext(
        model=model,
        mode=selected,
        root=context.root,
        repo=context.repo,
        checkpoints=context.checkpoints,
        checkpoint_manifest=context.checkpoint_manifest,
        default_variant=context.default_variant,
        config=context.config,
    )


def build_frame_adapter(model: str, context: AdapterContext, tracker_factory: TrackerFactory, mode: Optional[str] = None):
    ctx = _context(model, context, mode)
    spec = get_model_spec(model)
    return FrameTrackerAdapter(spec, ctx, tracker_factory)


def build_sequence_adapter(model: str, context: AdapterContext, factory: TrackerFactory, mode: Optional[str] = None):
    ctx = _context(model, context, mode)
    return SequenceTrackerAdapter(get_model_spec(model), ctx, factory)


def build_foundation_adapter(model: str, context: AdapterContext, factory: TrackerFactory, mode: Optional[str] = None):
    ctx = _context(model, context, mode)
    return FoundationVideoAdapter(get_model_spec(model), ctx, factory)


def build_model_adapter(model: str, context: AdapterContext, factory: TrackerFactory, mode: Optional[str] = None):
    """Build the correct adapter for one model without touching its internals."""

    if model in ("SAM2.1", "SAM2Long", "SAM3.1"):
        return build_foundation_adapter(model, context, factory, mode)
    return build_frame_adapter(model, context, factory, mode)


def model_builders() -> Mapping[str, Callable[..., Any]]:
    """Return all non-SSIA model entry points for CLI discovery."""

    return {
        model: (lambda context, factory, mode=None, _model=model: build_model_adapter(_model, context, factory, mode))
        for model in DEFAULT_MODES
    }
