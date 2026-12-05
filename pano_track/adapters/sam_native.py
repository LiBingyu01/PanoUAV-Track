"""Native SAM2/SAM2Long bridges used by the public adapter CLI.

The bridge only constructs the upstream predictor and converts the public
PanoUAV prompt into its documented video API.  Model weights and architecture
remain owned by the upstream repositories.
"""

from __future__ import annotations

import os
import sys
import time
import uuid
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

from ..native_protocol import annotation_box
from .base import AdapterConfigurationError, AdapterContext


_PREDICTOR_CACHE: Dict[str, Any] = {}


def _foundation_checkpoint(context: AdapterContext, relative_path: str) -> Path:
    explicit = context.config.get("checkpoint")
    checkpoint = Path(explicit) if explicit else Path(context.checkpoints) / relative_path
    if not checkpoint.is_file() or checkpoint.name.endswith(".part"):
        raise AdapterConfigurationError(f"Missing or incomplete {context.model} checkpoint: {checkpoint}")
    return checkpoint.resolve()


def _load_sam2_predictor(context: AdapterContext) -> Any:
    repo = Path(context.repo).resolve()
    checkpoint = _foundation_checkpoint(context, "checkpoints/sam2.1_hiera_large.pt")
    key = f"{context.model}:{repo}:{checkpoint}"
    if key in _PREDICTOR_CACHE:
        return _PREDICTOR_CACHE[key]
    if not repo.is_dir():
        raise AdapterConfigurationError(f"Missing SAM repository: {repo}")
    sys.path.insert(0, str(repo))
    try:
        from sam2.build_sam import build_sam2_video_predictor
    except Exception as exc:  # pragma: no cover - depends on native environment
        raise AdapterConfigurationError(
            f"Could not import {context.model} from {repo}: {exc}"
        ) from exc

    config = "configs/sam2.1/sam2.1_hiera_l.yaml"
    # Hydra resolves this config relative to the upstream repository's cwd.
    previous_cwd = Path.cwd()
    try:
        os.chdir(repo)
        predictor = build_sam2_video_predictor(
            config,
            str(checkpoint),
            device="cuda",
            mode="eval",
        )
    except Exception as exc:  # pragma: no cover - native model errors
        raise AdapterConfigurationError(
            f"Could not construct {context.model} predictor: {exc}"
        ) from exc
    finally:
        os.chdir(previous_cwd)
    _PREDICTOR_CACHE[key] = predictor
    return predictor


def _prompt_box(task: Any):
    x, y, w, h = annotation_box(task.init_bbox, task.width, task.height)
    return np.asarray([x, y, x + w, y + h], dtype=np.float32)


def _prompt_region(task: Any):
    # Used only to select one grounded instance in the visual-language mode.
    x1, y1, x2, y2 = _prompt_box(task)
    mask = np.zeros((task.height, task.width), dtype=bool)
    mask[int(np.floor(y1)):int(np.ceil(y2)), int(np.floor(x1)):int(np.ceil(x2))] = True
    return mask


class _SAM2VideoRunner:
    def __init__(self, predictor: Any, offload_propagated_masks: bool = False) -> None:
        self.predictor = predictor
        self.offload_propagated_masks = offload_propagated_masks

    def _propagate(self, state: Dict[str, Any], init_index: int) -> Any:
        if not self.offload_propagated_masks:
            return self.predictor.propagate_in_video(
                state,
                start_frame_idx=init_index,
            )

        # SAM2Long materializes every original-resolution mask in one list. On
        # long ERP sequences that list alone can exceed 80 GB of GPU memory.
        # Thresholding and offloading each completed mask here preserves the
        # adapter's binary-mask result without changing model inference/state.
        original = self.predictor._get_orig_video_res_output

        def _binary_mask_to_cpu(inference_state: Dict[str, Any], masks: Any) -> Any:
            any_res_masks, video_res_masks = original(inference_state, masks)
            return any_res_masks, (video_res_masks > 0).detach().cpu()

        self.predictor._get_orig_video_res_output = _binary_mask_to_cpu
        try:
            return self.predictor.propagate_in_video(
                state,
                start_frame_idx=init_index,
            )
        finally:
            self.predictor._get_orig_video_res_output = original

    def predict_task(self, task: Any) -> List[Dict[str, Any]]:
        if task.init_bbox is None:
            raise AdapterConfigurationError("SAM2 vision inference requires an initialization bbox")
        state = self.predictor.init_state(
            video_path=str(task.frame_dir),
            offload_video_to_cpu=True,
            offload_state_to_cpu=False,
        )
        # SAM2Long keeps these controls in the inference state (the upstream
        # VOS script sets the same defaults before adding its first mask).
        if hasattr(self.predictor, "_run_single_frame_inference") and "num_pathway" not in state:
            state["num_pathway"] = 3
            state["iou_thre"] = 0.1
            state["uncertainty"] = 2.0
        init_index = int(task.init_frame) - 1
        outputs: Dict[int, np.ndarray] = {}
        try:
            _frame_idx, object_ids, masks = self.predictor.add_new_points_or_box(
                inference_state=state,
                frame_idx=init_index,
                obj_id=1,
                box=_prompt_box(task),
            )
            if 1 in list(object_ids):
                object_index = list(object_ids).index(1)
                outputs[init_index] = (masks[object_index, 0] > 0).detach().cpu().numpy()
            propagated = self._propagate(state, init_index)
            if isinstance(propagated, tuple) and len(propagated) == 2:
                # SAM2Long's native implementation returns (object_ids, masks)
                # where masks is an ordered list beginning at init_index.
                object_ids, masks = propagated
                ids = list(object_ids)
                if 1 in ids:
                    object_index = ids.index(1)
                    for offset, mask_logits in enumerate(masks):
                        outputs[init_index + offset] = (
                            mask_logits[object_index, 0] > 0
                        ).detach().cpu().numpy()
            else:
                for frame_idx, object_ids, mask_logits in propagated:
                    ids = list(object_ids)
                    if 1 not in ids:
                        continue
                    object_index = ids.index(1)
                    outputs[int(frame_idx)] = (
                        mask_logits[object_index, 0] > 0
                    ).detach().cpu().numpy()
        finally:
            self.predictor.reset_state(state)
        return [
            {"mask": outputs[index]}
            if index in outputs
            else None
            for index in range(init_index, len(task.frames))
        ]


def build_sam2(context: AdapterContext, task: Any = None) -> _SAM2VideoRunner:
    """Factory for SAM2.1 and SAM2Long (their public video APIs are identical)."""

    return _SAM2VideoRunner(_load_sam2_predictor(context))


def build_sam21(context: AdapterContext, task: Any = None) -> _SAM2VideoRunner:
    return build_sam2(context, task)


def build_sam2long(context: AdapterContext, task: Any = None) -> _SAM2VideoRunner:
    return _SAM2VideoRunner(
        _load_sam2_predictor(context),
        offload_propagated_masks=True,
    )


def build_sam3(context: AdapterContext, task: Any = None) -> Any:
    checkpoint = _foundation_checkpoint(context, "checkpoints/sam3.1/sam3.1_multiplex.pt")
    key = f"{context.model}:{Path(context.repo).resolve()}:{checkpoint}"
    if key not in _PREDICTOR_CACHE:
        repo = Path(context.repo).resolve()
        sys.path.insert(0, str(repo))
        try:
            from sam3.model_builder import build_sam3_predictor
        except Exception as exc:  # pragma: no cover - native environment dependent
            raise AdapterConfigurationError(
                f"Could not import SAM3.1 from {repo}: {exc}"
            ) from exc
        bpe = repo / "sam3" / "assets" / "bpe_simple_vocab_16e6.txt.gz"
        try:
            _PREDICTOR_CACHE[key] = build_sam3_predictor(
                checkpoint_path=str(checkpoint),
                bpe_path=str(bpe),
                version="sam3.1",
                compile=False,
                warm_up=False,
                use_fa3=False,
                use_rope_real=False,
                async_loading_frames=False,
            )
        except Exception as exc:  # pragma: no cover - native model errors
            raise AdapterConfigurationError(
                f"Could not construct SAM3.1 predictor: {exc}"
            ) from exc
    return _SAM3VideoRunner(_PREDICTOR_CACHE[key], mode=context.mode)


def _to_numpy(value: Any) -> np.ndarray:
    if hasattr(value, "detach"):
        value = value.detach().cpu()
    if hasattr(value, "numpy"):
        value = value.numpy()
    return np.asarray(value)


class _SAM3VideoRunner:
    """Bridge SAM3.1's session API to the adapter's per-frame mask contract."""

    def __init__(self, predictor: Any, mode: str = "vision") -> None:
        if mode not in ("vision", "language", "vl"):
            raise AdapterConfigurationError(f"Unsupported SAM3.1 prompt mode: {mode}")
        self.predictor = predictor
        self.mode = mode

    @staticmethod
    def _masks(outputs: Any) -> Dict[int, np.ndarray]:
        if not isinstance(outputs, dict):
            return {}
        masks = outputs.get("out_binary_masks")
        ids = outputs.get("out_obj_ids")
        if masks is None or ids is None:
            return {}
        masks_array = _to_numpy(masks)
        ids_array = _to_numpy(ids).reshape(-1)
        return {int(obj_id): masks_array[index].astype(bool) for index, obj_id in enumerate(ids_array)}

    def predict_task(self, task: Any) -> List[Dict[str, Any]]:
        use_box = self.mode in ("vision", "vl")
        use_text = self.mode in ("language", "vl")
        if use_box and task.init_bbox is None:
            raise AdapterConfigurationError(f"SAM3.1/{self.mode} requires an initialization bbox")
        if use_text and not task.caption.strip():
            raise AdapterConfigurationError(f"SAM3.1/{self.mode} requires a caption")
        init_index = int(task.init_frame) - 1
        # The multiplex predictor's init_state intentionally omits
        # ``offload_state_to_cpu``; call start_session directly instead of the
        # generic dispatcher, whose default request includes that SAM2-only kwarg.
        state = self.predictor.model.init_state(
            resource_path=str(task.frame_dir),
            offload_video_to_cpu=True,
            async_loading_frames=False,
        )
        session_id = str(uuid.uuid4())
        self.predictor._all_inference_states[session_id] = {
            "state": state,
            "session_id": session_id,
            "start_time": time.time(),
            "last_use_time": time.time(),
        }
        outputs: Dict[int, np.ndarray] = {}
        try:
            if self.mode == "vision":
                # Multiplex bounding_boxes are semantic detector prompts. Use
                # the native instance prompt encoder's box-corner labels so
                # the supplied bbox creates a persistent object identity.
                x1, y1, x2, y2 = _prompt_box(task)
                prompt = self.predictor.handle_request({
                    "type": "add_prompt", "session_id": session_id,
                    "frame_index": init_index, "obj_id": 1,
                    "points": [[float(x1 / task.width), float(y1 / task.height)],
                               [float(x2 / task.width), float(y2 / task.height)]],
                    "point_labels": [2, 3], "rel_coordinates": True,
                })
                initial = self._masks(prompt.get("outputs", {}))
                selected = {1} & initial.keys()
            else:
                prompt_request = {
                    "type": "add_prompt", "session_id": session_id,
                    "frame_index": init_index, "text": task.caption,
                }
                if use_box:
                    x, y, w, h = annotation_box(task.init_bbox, task.width, task.height)
                    prompt_request["bounding_boxes"] = [[x / task.width, y / task.height,
                                                         w / task.width, h / task.height]]
                    prompt_request["bounding_box_labels"] = [1]
                prompt = self.predictor.handle_request(prompt_request)
                initial = self._masks(prompt.get("outputs", {}))
                selected = set()
                if use_box:
                    region = _prompt_region(task)
                    candidates = []
                    for obj_id, mask in initial.items():
                        if mask.shape != region.shape:
                            continue
                        overlap = int(np.logical_and(mask, region).sum())
                        if overlap:
                            union = int(np.logical_or(mask, region).sum())
                            candidates.append((overlap / union, -obj_id, obj_id))
                    if candidates:
                        selected = {max(candidates)[2]}
                elif initial:
                    selected = {max(initial, key=lambda obj_id: int(initial[obj_id].sum()))}

            if selected:
                outputs[init_index] = np.any([initial[obj_id] for obj_id in sorted(selected)], axis=0)
                # Register the initialized masks as the instances to propagate.
                # SAM3.1 chooses its native VOS path via action history; the old
                # force_tracker_propagation flag is unsupported and was ignored.
                model = self.predictor.model
                model.add_action_history(state, "add", frame_idx=init_index,
                                         obj_ids=sorted(selected))
                propagation, obj_ids = model.parse_action_history_for_propagation(state)
                if propagation != "propagation_partial" or not selected <= set(obj_ids or ()):
                    raise AdapterConfigurationError("SAM3.1 did not select instance propagation")
                for item in self.predictor.handle_stream_request({
                    "type": "propagate_in_video", "session_id": session_id,
                    "propagation_direction": "forward", "start_frame_index": init_index,
                    "max_frame_num_to_track": len(task.frames) - init_index,
                    # Outputs have already been copied to CPU below; release
                    # full-resolution GPU masks after each forward-only frame.
                    "evict_cached_frame_outputs": True,
                }):
                    frame_index = int(item["frame_index"])
                    current = self._masks(item.get("outputs", {}))
                    masks = [current[obj_id] for obj_id in sorted(selected) if obj_id in current]
                    if masks:
                        outputs[frame_index] = np.any(masks, axis=0)
        finally:
            try:
                self.predictor.handle_request({"type": "close_session", "session_id": session_id})
            except Exception:
                pass
        return [
            {"mask": outputs[index]}
            if index in outputs
            else None
            for index in range(init_index, len(task.frames))
        ]
