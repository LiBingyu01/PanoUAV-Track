"""Reusable prediction-file evaluation for model-specific environments."""

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Mapping, Optional, Sequence, Tuple

from .metrics import aggregate_results, evaluate_task
from .training import final_tasks


GOOD_CHECKPOINT_STATUSES = {"present", "downloaded", "linked", "present_copy"}


@dataclass(frozen=True)
class EvaluationBundle:
    aggregate: Dict[str, Any]
    per_task: Dict[str, Dict[str, Any]]


def evaluate_prediction_document(
    data_root: Path,
    split: str,
    document: Mapping[str, Any],
    mode: str,
    strict_frame_count: bool = True,
    max_tasks: Optional[int] = None,
) -> EvaluationBundle:
    """Evaluate one serialized prediction document under the frozen protocol."""

    predictions = document.get("predictions", document)
    if not isinstance(predictions, Mapping):
        raise ValueError("Prediction document must contain a mapping under 'predictions'")
    elapsed = document.get("elapsed_seconds", {})
    tasks = final_tasks(data_root, split, check_files=True, strict_frame_count=strict_frame_count)
    if max_tasks is not None:
        tasks = tasks[:max_tasks]
    expected_ids = {task.task_id for task in tasks}
    unknown = sorted(set(predictions) - expected_ids)
    if unknown:
        raise ValueError(f"Prediction document contains unknown tasks; first={unknown[:3]}")
    missing = sorted(expected_ids - set(predictions))
    if missing:
        raise ValueError(f"Prediction document misses {len(missing)} tasks; first={missing[:3]}")
    rows = []
    per_task: Dict[str, Dict[str, Any]] = {}
    durations = []
    for task in tasks:
        duration = elapsed.get(task.task_id) if isinstance(elapsed, Mapping) else None
        result = evaluate_task(task, predictions[task.task_id], duration, mode=mode)
        rows.append(result)
        per_task[task.task_id] = result.as_dict()
        if duration is not None:
            durations.append(float(duration))
    aggregate = aggregate_results(rows, sum(durations) if durations else None)
    return EvaluationBundle(aggregate, per_task)
