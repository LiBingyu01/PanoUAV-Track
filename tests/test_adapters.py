import json
from dataclasses import replace
from pathlib import Path
import tempfile
import time
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image
import torch

from pano_track.adapters import AdapterContext, DEFAULT_MODES, build_model_adapter, model_builders
from pano_track.adapters.pytracking_native import build as build_pytracking_native
from pano_track.adapters.sam_native import _SAM2VideoRunner, _SAM3VideoRunner
from pano_track.experiment import InferenceTask
from pano_track.model_interfaces import get_model_spec


class FakeFrameTracker:
    def initialize(self, image, info, *args):
        self.info = info
        return None

    def track(self, image, info=None):
        # Native tracker output is already in full-frame coordinates.
        return {"target_bbox": [2.0, 1.0, 4.0, 2.0], "score": 0.9}


class FakeSamPredictor:
    def predict_task(self, task):
        mask = np.zeros((task.height, task.width), dtype=np.uint8)
        mask[1:3, 0:2] = 1
        mask[1:3, task.width - 2 : task.width] = 1
        return {"predictions": [{"mask": mask} for _ in task.frames]}


class EmptySamPredictor:
    def predict_task(self, task):
        mask = np.zeros((task.height, task.width), dtype=np.uint8)
        return {"predictions": [{"mask": mask} for _ in task.frames]}


class FakeSam2LongPredictor:
    def _get_orig_video_res_output(self, inference_state, masks):
        return masks, masks

    def propagate_in_video(self, inference_state, start_frame_idx):
        mask = torch.tensor([[[[-1.0, 2.0]]]], device="cpu")
        output = self._get_orig_video_res_output(inference_state, mask)[1]
        return [1], [output]


class _FakeSam3Model:
    def init_state(self, **_kwargs):
        return {"action_history": []}

    def add_action_history(self, state, action_type, frame_idx=None, obj_ids=None):
        state["action_history"].append({"type": action_type, "obj_ids": obj_ids})

    def parse_action_history_for_propagation(self, state):
        if not state["action_history"]:
            return "propagation_full", None
        return "propagation_partial", state["action_history"][-1]["obj_ids"]


class FakeSam3Predictor:
    def __init__(self, initial_mask=None, initial_masks=None, stream_masks=None, error=None):
        self.model = _FakeSam3Model()
        self._all_inference_states = {}
        self.initial_masks = initial_masks if initial_masks is not None else (
            {} if initial_mask is None else {1: initial_mask})
        self.stream_masks = stream_masks
        self.error = error
        self.propagation_called = False
        self.requests = []
        self.stream_requests = []

    @staticmethod
    def output(masks):
        return {"out_obj_ids": np.asarray(list(masks)),
                "out_binary_masks": np.asarray(list(masks.values()))}

    def handle_request(self, request):
        self.requests.append(request)
        if request["type"] == "close_session":
            self._all_inference_states.pop(request["session_id"])
            return {}
        if "points" in request and self.initial_masks:
            masks = {request["obj_id"]: next(iter(self.initial_masks.values()))}
        else:
            masks = self.initial_masks
        return {"outputs": self.output(masks)}

    def handle_stream_request(self, request):
        self.propagation_called = True
        self.stream_requests.append(request)
        state = self._all_inference_states[request["session_id"]]["state"]
        assert self.model.parse_action_history_for_propagation(state)[0] == "propagation_partial"
        assert "force_tracker_propagation" not in request
        if self.error is not None:
            raise self.error
        masks = self.stream_masks if self.stream_masks is not None else self.initial_masks
        for frame in range(request["start_frame_index"], 2):
            yield {"frame_index": frame, "outputs": self.output(masks)}


class AdapterTest(unittest.TestCase):
    def _context(self, model, mode):
        spec = get_model_spec(model)
        return AdapterContext(
            model=model,
            mode=mode,
            root=Path("."),
            repo=spec.repo_path,
            checkpoints=Path("checkpoints") / model,
            checkpoint_manifest={"ready": True},
            default_variant="test",
        )

    def _task(self, root):
        frame_one = root / "00001.jpg"
        frame_two = root / "00002.jpg"
        image = Image.fromarray(np.zeros((6, 10, 3), dtype=np.uint8))
        image.save(frame_one)
        image.save(frame_two)
        return InferenceTask(
            split="test", domain="light", sequence_name="fake", track_id=1,
            category="car", caption="a car", init_frame=1,
            init_bbox=(8.0, 1.0, 4.0, 2.0),
            frames=(frame_one, frame_two), width=10, height=6,
            projection="equirectangular",
        )

    def test_all_non_ssia_builders_are_registered(self):
        self.assertEqual(set(model_builders()), set(DEFAULT_MODES))
        self.assertEqual(len(DEFAULT_MODES), 16)

    def test_frame_adapter_keeps_full_frame_prediction_coordinates(self):
        with tempfile.TemporaryDirectory() as tmp:
            task = self._task(Path(tmp))
            context = self._context("OSTrack", "vision")
            runner = build_model_adapter("OSTrack", context, lambda: FakeFrameTracker())
            predictions, elapsed = runner.predict(task)
            self.assertEqual(len(predictions), 2)
            self.assertGreater(elapsed, 0.0)
            self.assertEqual(predictions[0].bbox, (0., 1., 10., 2.))
            self.assertEqual(predictions[1].bbox, (2.0, 1.0, 4.0, 2.0))
            self.assertEqual(len(predictions[1].segments), 1)

    def test_frame_adapter_timing_excludes_frame_io(self):
        with tempfile.TemporaryDirectory() as tmp:
            task = self._task(Path(tmp))
            context = self._context("OSTrack", "vision")
            runner = build_model_adapter("OSTrack", context, lambda: FakeFrameTracker())

            def slow_read(_path):
                time.sleep(0.03)
                return np.zeros((6, 10, 3), dtype=np.uint8)

            with patch("pano_track.adapters.base._read_rgb", side_effect=slow_read):
                _predictions, elapsed = runner.predict(task)
            self.assertLess(elapsed, 0.03)

    def test_default_inference_preserves_full_frames_and_native_seam_init(self):
        original = np.arange(6 * 10 * 3, dtype=np.uint8).reshape(6, 10, 3)

        class NativeTracker:
            def initialize(self, image, info):
                np.testing.assert_array_equal(image, original)
                self.info = info
                self.state = list(info["init_bbox"])

            def initialize_circular(self, *args):
                raise AssertionError("Full-frame inference must use native initialization")

            def set_search_box(self, *args):
                raise AssertionError("Native state must not be rebased to a moving crop")

            def track(self, image, info=None):
                np.testing.assert_array_equal(image, original)
                assert self.state == [0., 1., 10., 2.]
                self.state = [2.0, 1.0, 4.0, 2.0]
                return {"target_bbox": self.state}

        with tempfile.TemporaryDirectory() as tmp:
            task = self._task(Path(tmp))
            context = self._context("MCITrack", "vision")
            tracker = NativeTracker()
            runner = build_model_adapter("MCITrack", context, lambda: tracker)
            with patch("pano_track.adapters.base._read_rgb", return_value=original):
                predictions, _ = runner.predict(task)
            self.assertEqual(tracker.info["init_bbox"], [0., 1., 10., 2.])
            self.assertNotIn("init_segments", tracker.info)
            self.assertNotIn("seam_aware", tracker.info)
            self.assertEqual(predictions[1].bbox, (2.0, 1.0, 4.0, 2.0))

    def test_obsolete_circular_request_is_rejected(self):
        context = replace(self._context("MCITrack", "vision"), config={"circular_crop": True})
        with self.assertRaisesRegex(RuntimeError, "Circular inference crops were removed"):
            build_model_adapter("MCITrack", context, lambda: FakeFrameTracker())

    def test_sam_mask_adapter_returns_segments(self):
        with tempfile.TemporaryDirectory() as tmp:
            task = self._task(Path(tmp))
            context = self._context("SAM2.1", "vision")
            runner = build_model_adapter("SAM2.1", context, lambda: FakeSamPredictor())
            predictions, _elapsed = runner.predict(task)
            self.assertEqual(len(predictions), 2)
            self.assertEqual(len(predictions[0].segments), 1)
            self.assertEqual(predictions[0].bbox, (0., 1., 10., 2.))

    def test_empty_sam_mask_is_a_missing_prediction(self):
        with tempfile.TemporaryDirectory() as tmp:
            task = self._task(Path(tmp))
            context = self._context("SAM2.1", "vision")
            runner = build_model_adapter("SAM2.1", context, lambda: EmptySamPredictor())
            predictions, _elapsed = runner.predict(task)
            self.assertEqual(predictions, [None, None])

    def test_sam2long_offloads_binary_propagated_masks_and_restores_method(self):
        predictor = FakeSam2LongPredictor()
        original = predictor._get_orig_video_res_output.__func__
        runner = _SAM2VideoRunner(predictor, offload_propagated_masks=True)
        _ids, masks = runner._propagate({}, 0)
        self.assertEqual(masks[0].dtype, torch.bool)
        self.assertEqual(masks[0].device.type, "cpu")
        self.assertEqual(masks[0].tolist(), [[[[False, True]]]])
        self.assertIs(predictor._get_orig_video_res_output.__func__, original)

    def test_sam3_skips_propagation_when_prompt_has_no_object(self):
        with tempfile.TemporaryDirectory() as tmp:
            task = self._task(Path(tmp))
            predictor = FakeSam3Predictor()
            output = _SAM3VideoRunner(predictor).predict_task(task)
            self.assertEqual(output, [None, None])
            self.assertFalse(predictor.propagation_called)

    def test_sam3_native_prompts_obey_selected_mode(self):
        with tempfile.TemporaryDirectory() as tmp:
            task = self._task(Path(tmp))
            for mode in ("vision", "language", "vl"):
                with self.subTest(mode=mode):
                    predictor = FakeSam3Predictor()
                    _SAM3VideoRunner(predictor, mode=mode).predict_task(task)
                    requests = [r for r in predictor.requests if r["type"] == "add_prompt"]
                    request = requests[0]
                    self.assertEqual("text" in request, mode in ("language", "vl"))
                    if mode == "vision":
                        self.assertEqual(len(requests), 1)
                        self.assertEqual([r["obj_id"] for r in requests], [1])
                        for r in requests:
                            self.assertEqual(r["point_labels"], [2, 3])
                            self.assertNotIn("bounding_boxes", r)
                        np.testing.assert_allclose(requests[0]["points"], [[0, 1/6], [1, 3/6]])
                    else:
                        self.assertEqual(request["text"], task.caption)
                        self.assertEqual("bounding_boxes" in request, mode == "vl")
                        if mode == "vl":
                            np.testing.assert_allclose(request["bounding_boxes"],
                                                       [[0, 1/6, 1, 2/6]])

    def test_sam3_selects_one_instance_without_seam_merging(self):
        with tempfile.TemporaryDirectory() as tmp:
            task = self._task(Path(tmp))
            left = np.zeros((task.height, task.width), dtype=bool)
            right = left.copy()
            unrelated = left.copy()
            left[1:3, :2] = True
            right[1:3, 8:] = True
            unrelated[4:6, 3:7] = True
            predictor = FakeSam3Predictor(initial_masks={10: left, 20: right, 30: unrelated},
                                          stream_masks={10: left, 20: right, 99: unrelated})
            output = _SAM3VideoRunner(predictor, mode="vl").predict_task(task)
            np.testing.assert_array_equal(output[1]["mask"], left)
            self.assertTrue(predictor.propagation_called)
            self.assertFalse(predictor._all_inference_states)

    def test_sam3_vl_missing_target_does_not_select_unrelated_instance(self):
        with tempfile.TemporaryDirectory() as tmp:
            task = self._task(Path(tmp))
            unrelated = np.zeros((task.height, task.width), dtype=bool)
            unrelated[4:6, 3:7] = True
            predictor = FakeSam3Predictor(initial_mask=unrelated)
            output = _SAM3VideoRunner(predictor, mode="vl").predict_task(task)
            self.assertEqual(output, [None, None])
            self.assertFalse(predictor.propagation_called)

    def test_sam3_does_not_switch_identity_when_selected_object_is_missing(self):
        with tempfile.TemporaryDirectory() as tmp:
            task = self._task(Path(tmp))
            mask = np.zeros((task.height, task.width), dtype=bool)
            mask[1:3, 8:] = True
            predictor = FakeSam3Predictor(initial_mask=mask, stream_masks={99: mask})
            output = _SAM3VideoRunner(predictor, mode="vl").predict_task(task)
            self.assertIsNotNone(output[0])
            self.assertIsNone(output[1])

    def test_sam3_propagation_failure_is_reported_and_session_closed(self):
        with tempfile.TemporaryDirectory() as tmp:
            task = self._task(Path(tmp))
            mask = np.zeros((task.height, task.width), dtype=bool)
            mask[1:3, 8:] = True
            predictor = FakeSam3Predictor(initial_mask=mask,
                error=RuntimeError("No points are provided; please add points first"))
            with self.assertRaisesRegex(RuntimeError, "No points"):
                _SAM3VideoRunner(predictor, mode="vl").predict_task(task)
            self.assertFalse(predictor._all_inference_states)

    def test_pytracking_factory_requires_final_checkpoint(self):
        context = self._context("OSTrack", "vision")
        with self.assertRaisesRegex(RuntimeError, "requires --checkpoint"):
            build_pytracking_native(context)

    def test_inference_only_adapter_rejects_training(self):
        context = self._context("SAM3.1", "vision")
        runner = build_model_adapter("SAM3.1", context, lambda: FakeSamPredictor())
        with self.assertRaises(RuntimeError):
            runner.train_epoch([], 1)


if __name__ == "__main__":
    unittest.main()
