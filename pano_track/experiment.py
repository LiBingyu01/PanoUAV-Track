"""Model-agnostic train/validation/best-checkpoint/test lifecycle."""

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any, Callable, Dict, Mapping, Optional, Protocol, Sequence, Tuple, Union

from .benchmark import TrackingTask
from .metrics import aggregate_results, evaluate_task, write_evaluation
from .training import PanoTrainDataset, final_tasks
from .model_interfaces import get_model_spec
from .native_protocol import annotation_box


class PanoRunner(Protocol):
    """Contract implemented by a model-specific isolated adapter.

    The runner owns the upstream model, optimizer, native losses and checkpoint
    format.  It receives PanoTrainDataset samples whose GT has already been
    converted to a planar annotation envelope; it must never read future GT during predict().
    """

    def train_epoch(self, dataset: PanoTrainDataset, epoch: int) -> Mapping[str, float]: ...

    def predict(self, task: "InferenceTask", split: str) -> Union[Sequence[Any], Tuple[Sequence[Any], float]]: ...

    def save_checkpoint(self, path: Path, epoch: int, val_metrics: Mapping[str, Any]) -> None: ...

    def load_checkpoint(self, path: Path) -> None: ...


@dataclass(frozen=True)
class ExperimentPaths:
    root: Path
    model: str
    run_name: str

    @property
    def directory(self) -> Path:
        return self.root / self.model / self.run_name

    @property
    def checkpoint_dir(self) -> Path:
        return self.directory / "checkpoints"


@dataclass(frozen=True)
class InferenceTask:
    """Prompt-only task passed to a runner; it contains no evaluation GT."""

    split: str
    domain: str
    sequence_name: str
    track_id: int
    category: str
    caption: str
    init_frame: int
    init_bbox: Optional[Tuple[float, float, float, float]]
    frames: Tuple[Path, ...]
    width: int
    height: int
    projection: str

    @property
    def task_id(self) -> str:
        return f"{self.domain}/{self.sequence_name}/track-{self.track_id}"

    @property
    def frame_dir(self) -> Path:
        return self.frames[0].parent


def build_inference_task(task: TrackingTask, mode: str) -> InferenceTask:
    """Remove future GT and language-mode initialization geometry."""

    if mode not in ("vision", "language", "vl"):
        raise ValueError(f"Unknown benchmark mode: {mode!r}")
    return InferenceTask(
        split=task.split,
        domain=task.domain,
        sequence_name=task.sequence_name,
        track_id=task.track_id,
        category=task.category,
        caption=task.caption,
        init_frame=task.init_frame,
        init_bbox=None if mode == "language" else annotation_box(task.init_bbox, task.width, task.height),
        frames=task.frames,
        width=task.width,
        height=task.height,
        projection=task.projection,
    )


def _score(metrics: Mapping[str, Any]) -> float:
    value = metrics.get("AUC(%)")
    return float(value) if isinstance(value, (int, float)) else float("-inf")


def run_experiment(
    runner: PanoRunner,
    data_root: Path,
    model_name: str,
    output_root: Path,
    mode: str = "vision",
    run_name: str = "default",
    epochs: int = 1,
    validation_interval: int = 1,
    crop_size: Tuple[int, int] = (512, 512),
    max_frames_per_task: Optional[int] = None,
) -> Dict[str, Any]:
    """Train on train, select by val AUC, reload best, and score test."""

    if epochs <= 0 or validation_interval <= 0:
        raise ValueError("epochs and validation_interval must be positive")
    if mode not in ("vision", "language", "vl"):
        raise ValueError(f"Unknown benchmark mode: {mode!r}")
    try:
        spec = get_model_spec(model_name)
    except KeyError:
        spec = None
    if spec is not None and spec.category == "foundation":
        raise ValueError(
            f"{model_name} is inference-only in this benchmark; use scripts/run_model_adapter.py"
        )
    paths = ExperimentPaths(Path(output_root), model_name, run_name)
    paths.checkpoint_dir.mkdir(parents=True, exist_ok=True)
    train_tasks = final_tasks(data_root, "train", check_files=True)
    val_tasks = final_tasks(data_root, "val", check_files=True)
    test_tasks = final_tasks(data_root, "test", check_files=True)
    train_dataset = PanoTrainDataset(
        train_tasks,
        crop_size=crop_size,
        include_init=True,
        max_frames_per_task=max_frames_per_task,
    )

    history = []
    best_score = float("-inf")
    best_path = paths.checkpoint_dir / "best.pt"
    for epoch in range(1, epochs + 1):
        train_stats = dict(runner.train_epoch(train_dataset, epoch))
        if epoch % validation_interval != 0 and epoch != epochs:
            history.append({"epoch": epoch, "train": train_stats, "val": None})
            (paths.directory / "history.json").write_text(
                json.dumps(history, indent=2, ensure_ascii=False) + "\n"
            )
            continue
        val_aggregate, val_per_task = _evaluate_runner(runner, val_tasks, "val", mode)
        epoch_record = {"epoch": epoch, "train": train_stats, "val": val_aggregate}
        history.append(epoch_record)
        runner.save_checkpoint(paths.checkpoint_dir / f"epoch_{epoch:04d}.pt", epoch, val_aggregate)
        score = _score(val_aggregate)
        if score == float("-inf"):
            raise RuntimeError(
                f"Validation produced no AUC at epoch {epoch}; refusing to select a checkpoint"
            )
        if score > best_score:
            best_score = score
            runner.save_checkpoint(best_path, epoch, val_aggregate)
        (paths.directory / "history.json").write_text(json.dumps(history, indent=2, ensure_ascii=False) + "\n")
        write_evaluation(paths.directory / f"val_epoch_{epoch:04d}.json", val_aggregate, val_per_task,
                         {"model": model_name, "mode": mode, "epoch": epoch, "split": "val"})

    if not best_path.is_file():
        raise RuntimeError(f"Runner did not create the best checkpoint: {best_path}")
    runner.load_checkpoint(best_path)
    test_aggregate, test_per_task = _evaluate_runner(runner, test_tasks, "test", mode)
    write_evaluation(paths.directory / "test_best.json", test_aggregate, test_per_task,
                     {"model": model_name, "mode": mode, "split": "test", "best_checkpoint": str(best_path)})
    summary = {
        "model": model_name,
        "mode": mode,
        "data_root": str(Path(data_root).resolve()),
        "run": str(paths.directory),
        "best_checkpoint": str(best_path),
        "best_val_auc": None if best_score == float("-inf") else best_score,
        "test": test_aggregate,
        "validation_interval": validation_interval,
        "epochs": history,
    }
    (paths.directory / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n")
    return summary


def evaluate_runner(
    runner: Any,
    tasks: Sequence[TrackingTask],
    split: str,
    mode: str,
    max_tasks: Optional[int] = None,
):
    """Evaluate an inference adapter without invoking training or model GT."""

    selected = tuple(tasks[:max_tasks] if max_tasks is not None else tasks)
    return _evaluate_runner(runner, selected, split, mode)


def _evaluate_runner(runner: PanoRunner, tasks: Sequence[TrackingTask], split: str, mode: str):
    rows = []
    per_task = {}
    total_time = 0.0
    measured = False
    for task in tasks:
        output = runner.predict(build_inference_task(task, mode), split)
        elapsed = None
        predictions = output
        if isinstance(output, tuple) and len(output) == 2 and isinstance(output[1], (float, int, type(None))):
            predictions, elapsed = output
        result = evaluate_task(task, predictions, elapsed, mode=mode)
        rows.append(result)
        per_task[task.task_id] = result.as_dict()
        if elapsed is not None:
            total_time += float(elapsed)
            measured = True
    return aggregate_results(rows, total_time if measured else None), per_task
