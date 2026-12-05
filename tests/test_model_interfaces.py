import csv
import json
import tempfile
import unittest
from pathlib import Path

from pano_track.benchmark import iter_final_tasks
from pano_track.model_interfaces import (
    FrameTrackerSession,
    PromptMode,
    UnsupportedModeError,
    audit_model_sources,
    build_native_init,
    build_prompt,
    build_sequence_request,
    get_model_spec,
    load_model_specs,
    normalize_prediction,
)


class FakeTracker:
    def __init__(self):
        self.init_info = None
        self.track_info = None
        self.state = None

    def initialize(self, image, info):
        self.init_info = info
        self.state = info.get("init_bbox", [5, 6, 7, 8])

    def track(self, image, info=None):
        self.track_info = info
        return {"target_bbox": [11, 12, 13, 14], "score": 0.9}


class ModelInterfacesTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        split = "test"
        domain = "light"
        name = "sample"
        (self.root / "split" / domain).mkdir(parents=True)
        (self.root / "split" / domain / f"{split}.txt").write_text(name + "\n")
        frame_dir = self.root / split / domain / "sequences" / name
        annotation_dir = self.root / split / domain / "annotations" / name
        frame_dir.mkdir(parents=True)
        annotation_dir.mkdir(parents=True)
        (annotation_dir / "sequence.json").write_text(json.dumps({
            "name": name, "num_frames": 2, "width": 100, "height": 50,
            "projection": "equirectangular", "num_targets": 2,
        }))
        (annotation_dir / "objects.json").write_text(json.dumps({"objects": [
            {"track_id": 1, "category": "car", "caption": "the red car", "init_frame": 1,
             "init_bbox": [10, 10, 20, 10]},
            {"track_id": 2, "category": "person", "caption": "the person at the seam", "init_frame": 1,
             "init_bbox": [95, 10, 5, 10]},
        ]}))
        with (annotation_dir / "gt.txt").open("w", newline="") as handle:
            writer = csv.writer(handle)
            writer.writerows([
                [1, 1, 10, 10, 20, 10, 1, 0, 0, 0],
                [2, 1, 11, 10, 20, 10, 1, 0, 0, 0],
                [1, 2, 95, 10, 5, 10, 1, 0, 1, 0],
                [1, 2, 0, 10, 4, 10, 1, 0, 1, 1],
                [2, 2, 90, 10, 10, 10, 1, 0, 0, 0],
            ])
        self.tasks = list(iter_final_tasks(self.root, split, domains=[domain]))

    def tearDown(self):
        self.temp.cleanup()

    def test_final_layout_becomes_target_tasks(self):
        self.assertEqual(len(self.tasks), 2)
        self.assertEqual(self.tasks[0].task_id, "light/sample/track-1")
        self.assertFalse(self.tasks[0].init_ground_truth.crosses_seam)
        self.assertTrue(self.tasks[1].init_ground_truth.crosses_seam)

    def test_language_prompt_has_no_gt_bbox(self):
        task = self.tasks[0]
        for model, field in (("UVLTrack", "language"), ("JointNLT", "init_nlp"), ("MVLM", "init_nlp")):
            native = build_native_init(get_model_spec(model), build_prompt(task, PromptMode.LANGUAGE))
            self.assertEqual(native[field], "the red car")
            self.assertNotIn("init_bbox", native)
            self.assertNotIn("init_segments", native)

    def test_seam_visual_prompt_is_one_planar_envelope(self):
        prompt = build_prompt(self.tasks[1], PromptMode.VISION)
        self.assertEqual(prompt.init_bbox, (0.0, 10.0, 100.0, 10.0))
        native = build_native_init(get_model_spec("OSTrack"), prompt)
        self.assertEqual(native["init_bbox"], [0.0, 10.0, 100.0, 10.0])
        self.assertNotIn("seam_aware", native)
        self.assertNotIn("init_segments", native)
        prompt = build_prompt(self.tasks[1], PromptMode.LANGUAGE)
        self.assertIsNone(prompt.init_bbox)

    def test_protocol_conflicts_are_rejected(self):
        with self.assertRaises(UnsupportedModeError):
            build_sequence_request(get_model_spec("DUTrack"), self.tasks[0], PromptMode.LANGUAGE)
        dutrack = build_sequence_request(get_model_spec("DUTrack"), self.tasks[0], PromptMode.VL)
        self.assertEqual(dutrack["native_prompt"]["class"], "car")

    def test_frame_tracker_session(self):
        tracker = FakeTracker()
        session = FrameTrackerSession(get_model_spec("OSTrack"), tracker, PromptMode.VISION)
        self.assertIsNone(session.initialize(object(), self.tasks[0]))
        self.assertEqual(tracker.init_info["init_bbox"], [10.0, 10.0, 20.0, 10.0])
        result = session.track(object())
        self.assertEqual(result.bbox, (11.0, 12.0, 13.0, 14.0))
        self.assertEqual(result.score, 0.9)

    def test_segment_union_prediction_is_preserved(self):
        result = normalize_prediction(
            {"segments": [[98, 10, 2, 10], [0, 10, 5, 10]], "score": 0.8},
            image_width=100,
        )
        self.assertEqual(result.bbox, (0.0, 10.0, 100.0, 10.0))
        self.assertEqual(len(result.segments), 2)

    def test_frame_tracker_uses_planar_envelope_with_native_padding(self):
        tracker = FakeTracker()
        session = FrameTrackerSession(get_model_spec("OSTrack"), tracker, PromptMode.VISION)
        task = self.tasks[1]
        image = __import__("numpy").zeros((50, 100, 3), dtype="uint8")
        initial = session.initialize(image, task)
        self.assertIsNone(initial)
        self.assertNotIn("seam_aware", tracker.init_info)
        self.assertNotIn("init_segments", tracker.init_info)
        self.assertEqual(tracker.init_info["init_bbox"], [0.0, 10.0, 100.0, 10.0])
        result = session.track(image)
        self.assertEqual(result.bbox, (11.0, 12.0, 13.0, 14.0))

    def test_sequence_request_contains_prompts_only(self):
        request = build_sequence_request(get_model_spec("DUTrack"), self.tasks[0], PromptMode.VL)
        self.assertEqual(request["native_prompt"]["init_bbox"], [10.0, 10.0, 20.0, 10.0])
        self.assertEqual(request["native_prompt"]["class"], "car")
        self.assertNotIn("ground_truth", request)

    def test_native_state_is_not_rebased_between_frames(self):
        class MovingTracker(FakeTracker):
            def track(self, image, info=None):
                self.state[0] += 7
                self.state[1] += 2
                return {"target_bbox": self.state, "best_score": 0.75}

        task = self.tasks[1]
        tracker = MovingTracker()
        session = FrameTrackerSession(get_model_spec("ODTrack"), tracker, PromptMode.VISION)
        image = __import__("numpy").zeros((50, 100, 3), dtype="uint8")
        session.initialize(image, task)
        for step in range(1, 20):
            result = session.track(image)
            self.assertAlmostEqual(tracker.state[0], 7*step)
            self.assertAlmostEqual(result.bbox[0], 7*step)
            self.assertAlmostEqual(result.bbox[1], task.init_bbox[1]+2*step)
            self.assertEqual(result.score, 0.75)

    def test_registry_matches_sources(self):
        specs = load_model_specs()
        self.assertEqual(len(specs), 16)
        self.assertEqual(audit_model_sources(specs.values())["failures"], [])


if __name__ == "__main__":
    unittest.main()
