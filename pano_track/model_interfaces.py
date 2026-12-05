"""Protocol-safe adapters between PanoUAV tasks and heterogeneous trackers."""

from dataclasses import dataclass
from enum import Enum
import json
from pathlib import Path
from typing import Any, Dict, Iterable, Mapping, Optional, Tuple

from .benchmark import TrackingTask
from .native_protocol import annotation_box, envelope


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_REGISTRY = PROJECT_ROOT / "configs" / "model_interfaces.json"


class PromptMode(str, Enum):
    VISION = "vision"
    LANGUAGE = "language"
    VL = "vl"


class InterfaceError(ValueError):
    pass


class UnsupportedModeError(InterfaceError):
    pass


@dataclass(frozen=True)
class ModelSpec:
    name: str
    category: str
    repo_path: Path
    status: str
    adapter_kind: str
    paper_modes: Tuple[str, ...]
    benchmark_modes: Tuple[str, ...]
    native_modes: Tuple[str, ...]
    mode_settings: Mapping[str, Mapping[str, Any]]
    entrypoints: Tuple[Path, ...]
    source_probes: Tuple[Mapping[str, Any], ...]
    notes: Tuple[str, ...]

    def supports(self, mode: PromptMode) -> bool:
        return mode.value in self.benchmark_modes


@dataclass(frozen=True)
class ModelPrompt:
    mode: PromptMode
    sequence_name: str
    track_id: int
    init_bbox: Optional[Tuple[float, float, float, float]]
    language: Optional[str]
    category: str
    frame_size: Tuple[int, int]


@dataclass(frozen=True)
class Prediction:
    bbox: Tuple[float, float, float, float]
    score: Optional[float] = None
    segments: Optional[Tuple[Tuple[float, float, float, float], ...]] = None


def load_model_specs(path: Path = DEFAULT_REGISTRY) -> Dict[str, ModelSpec]:
    document = json.loads(Path(path).read_text())
    specs = {}
    for item in document["models"]:
        name = item["name"]
        if name in specs:
            raise ValueError(f"Duplicate model interface: {name}")
        specs[name] = ModelSpec(
            name=name,
            category=item["category"],
            repo_path=PROJECT_ROOT / item["repo_path"],
            status=item["status"],
            adapter_kind=item["adapter_kind"],
            paper_modes=tuple(item.get("paper_modes", ())),
            benchmark_modes=tuple(item.get("benchmark_modes", ())),
            native_modes=tuple(item.get("native_modes", ())),
            mode_settings=item.get("mode_settings", {}),
            entrypoints=tuple(PROJECT_ROOT / value for value in item.get("entrypoints", ())),
            source_probes=tuple(item.get("source_probes", ())),
            notes=tuple(item.get("notes", ())),
        )
    return specs


def get_model_spec(name: str, path: Path = DEFAULT_REGISTRY) -> ModelSpec:
    specs = load_model_specs(path)
    try:
        return specs[name]
    except KeyError as exc:
        raise KeyError(f"Unknown model {name!r}; choices: {', '.join(sorted(specs))}") from exc


def build_prompt(task: TrackingTask, mode: PromptMode) -> ModelPrompt:
    mode = PromptMode(mode)
    needs_bbox = mode in (PromptMode.VISION, PromptMode.VL)
    language = task.caption if mode in (PromptMode.LANGUAGE, PromptMode.VL) else None
    if language is not None and not language.strip():
        raise InterfaceError(f"{task.task_id} has an empty language prompt")
    return ModelPrompt(
        mode=mode,
        sequence_name=task.sequence_name,
        track_id=task.track_id,
        init_bbox=annotation_box(task.init_bbox, task.width, task.height) if needs_bbox else None,
        language=language,
        category=task.category,
        frame_size=(task.width, task.height),
    )


def build_native_init(spec: ModelSpec, prompt: ModelPrompt) -> Dict[str, Any]:
    """Map a benchmark prompt to upstream kwargs without leaking language-mode GT."""

    if not spec.supports(prompt.mode):
        reason = " ".join(spec.notes)
        raise UnsupportedModeError(
            f"{spec.name} is not approved for {prompt.mode.value!r} benchmark mode. {reason}".strip()
        )
    setting = dict(spec.mode_settings.get(prompt.mode.value, {}))
    style = setting.get("prompt_style")
    info: Dict[str, Any] = {}
    if style in ("bbox", "bbox_nlp", "bbox_language", "bbox_class"):
        if prompt.init_bbox is None:
            raise InterfaceError(f"{spec.name}/{prompt.mode.value} requires an initialization bbox")
        info["init_bbox"] = list(prompt.init_bbox)
    if style in ("nlp", "bbox_nlp"):
        info["init_nlp"] = prompt.language
    elif style in ("language", "bbox_language"):
        info["language"] = prompt.language
    elif style == "bbox_class":
        info["class"] = prompt.category
    elif style == "sam_box":
        if prompt.init_bbox is None:
            raise InterfaceError(f"{spec.name}/{prompt.mode.value} requires an initialization bbox")
        x, y, width, height = prompt.init_bbox
        info["box_xyxy"] = [x, y, x + width, y + height]
        info["obj_id"] = prompt.track_id
    elif style == "trackit_bbox":
        if prompt.init_bbox is None:
            raise InterfaceError(f"{spec.name}/{prompt.mode.value} requires an initialization bbox")
        info["init_bbox"] = list(prompt.init_bbox)
    elif style not in (None, "bbox", "bbox_nlp", "bbox_language", "bbox_class", "nlp", "language"):
        raise InterfaceError(f"Unknown prompt style {style!r} for {spec.name}")
    info["sequence_name"] = prompt.sequence_name
    info["track_id"] = prompt.track_id
    return info


def normalize_prediction(
    output: Any,
    field: str = "target_bbox",
    image_width: Optional[float] = None,
) -> Prediction:
    if isinstance(output, Prediction):
        bbox = output.bbox
        return Prediction(bbox=bbox, score=output.score, segments=output.segments)
    raw_segments = output.get("segments") if isinstance(output, Mapping) else None
    segments = None
    if raw_segments is not None:
        segments = tuple(
            tuple(float(component) for component in segment)
            for segment in raw_segments
        )
    value = output.get(field, output.get("bbox")) if isinstance(output, Mapping) else output
    if value is None and segments is None:
        raise InterfaceError(f"Tracker output contains neither {field!r} nor 'segments'")
    if value is None:
        value = envelope(segments)
    if hasattr(value, "detach"):
        value = value.detach().cpu().tolist()
    elif hasattr(value, "tolist"):
        value = value.tolist()
    if len(value) != 4:
        raise InterfaceError(f"Expected one xywh prediction, got {value!r}")
    bbox = tuple(float(component) for component in value)
    score = None
    if isinstance(output, Mapping):
        raw_score = output.get("score", output.get("best_score"))
        if raw_score is not None:
            score = float(raw_score)
    return Prediction(bbox=bbox, score=score, segments=segments)


class FrameTrackerSession:
    """Run an already-constructed PyTracking-style tracker through one API.

    Construction and checkpoint loading remain inside each upstream model's
    isolated environment. This wrapper aligns only initialization, per-frame
    calls, and output normalization.
    """

    def __init__(self, spec: ModelSpec, tracker: Any, mode: PromptMode):
        if spec.adapter_kind not in ("frame_tracker", "frame_tracker_video_name", "trackit_dataset"):
            raise InterfaceError(f"{spec.name} uses {spec.adapter_kind}, not a frame tracker")
        self.spec = spec
        self.tracker = tracker
        self.mode = PromptMode(mode)
        self._track_info: Dict[str, Any] = {}
        self._width: Optional[int] = None
        self.initialized = False

    def initialize(self, image: Any, task: TrackingTask) -> Optional[Prediction]:
        prompt = build_prompt(task, self.mode)
        self._width = task.width
        info = build_native_init(self.spec, prompt)
        self._track_info = {key: value for key, value in info.items() if key in ("class",)}
        if self.spec.adapter_kind == "frame_tracker_video_name":
            output = self.tracker.initialize(image, info, task.sequence_name)
        else:
            output = self.tracker.initialize(image, info)
        self.initialized = True

        # Language grounding models store their first-frame prediction as state.
        if self.mode == PromptMode.LANGUAGE and hasattr(self.tracker, "state"):
            return normalize_prediction(self.tracker.state, image_width=self._width)
        if output is not None and isinstance(output, Mapping) and any(
            key in output for key in ("target_bbox", "bbox", "segments")
        ):
            return normalize_prediction(output, image_width=self._width)
        return None

    def track(self, image: Any) -> Prediction:
        if not self.initialized:
            raise InterfaceError("Tracker session must be initialized before track()")
        output = self.tracker.track(image, self._track_info or None)
        return normalize_prediction(output, image_width=self._width)


def build_sequence_request(spec: ModelSpec, task: TrackingTask, mode: PromptMode) -> Dict[str, Any]:
    """Build a serializable request for Trackit or SAM video bridges."""

    prompt = build_prompt(task, PromptMode(mode))
    native = build_native_init(spec, prompt)
    setting = dict(spec.mode_settings.get(prompt.mode.value, {}))
    return {
        "model": spec.name,
        "adapter_kind": spec.adapter_kind,
        "mode": prompt.mode.value,
        "task_id": task.task_id,
        "frames": [str(path) for path in task.frames[task.init_frame - 1 :]],
        "frame_dir": str(task.frame_dir),
        "native_prompt": native,
        "required_config": setting.get("required_config", {}),
        "output": {"bbox_format": "xywh", "coordinate_origin": 0},
    }


def audit_model_sources(specs: Optional[Iterable[ModelSpec]] = None) -> Dict[str, Any]:
    """Check that every registered mapping is still supported by local source."""

    selected = tuple(specs) if specs is not None else tuple(load_model_specs().values())
    failures = []
    checked = 0
    for spec in selected:
        if not spec.repo_path.is_dir():
            failures.append(f"{spec.name}: missing repository {spec.repo_path}")
            continue
        for entrypoint in spec.entrypoints:
            checked += 1
            if not entrypoint.is_file():
                failures.append(f"{spec.name}: missing entrypoint {entrypoint}")
        for probe in spec.source_probes:
            path = PROJECT_ROOT / probe["path"]
            checked += 1
            if not path.is_file():
                failures.append(f"{spec.name}: missing probe file {path}")
                continue
            source = path.read_text(errors="replace")
            for token in probe["contains"]:
                if token not in source:
                    failures.append(f"{spec.name}: {path} no longer contains {token!r}")
    return {"models": len(selected), "checks": checked, "failures": failures}
