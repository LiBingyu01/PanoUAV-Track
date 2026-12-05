import unittest
from types import SimpleNamespace

import numpy as np

from pano_track.adapters.base import AdapterConfigurationError
from pano_track.adapters.language_native import JointNLTLanguageTracker, MVLMLanguageTracker


class LanguageBoundaryTest(unittest.TestCase):
    def test_language_wrappers_reject_ground_truth_boxes(self):
        joint = JointNLTLanguageTracker(SimpleNamespace(test_method="JOINT"))
        for field in ("init_bbox", "circular_init_bbox", "init_segments"):
            with self.assertRaises(AdapterConfigurationError):
                joint.initialize(None, {field: [4, 5, 6, 7], "init_nlp": "the car"})

    def test_mvlm_first_frame_is_grounded_before_reporting(self):
        class Native:
            template_free = multi_modal_language = use_nlp = True
            network = SimpleNamespace(encoder=SimpleNamespace(body=SimpleNamespace(template_free=True)))
            calls = 0

            def initialize(self, image, info):
                self.state = info["init_bbox"]
                self.text = info["init_nlp"]

            def track(self, image, info=None):
                self.calls += 1
                self.state = [3.0, 4.0, 5.0, 6.0]
                return {"target_bbox": self.state}

        native = Native()
        tracker = MVLMLanguageTracker(native)
        result = tracker.initialize(np.zeros((40, 80, 3)), {"init_nlp": "the car"})
        self.assertEqual(native.calls, 1)
        self.assertEqual(result["target_bbox"], [3.0, 4.0, 5.0, 6.0])
        self.assertEqual(tracker.state, result["target_bbox"])
        self.assertEqual(native.text, "the car")
        with self.assertRaises(AdapterConfigurationError):
            tracker.initialize(None, {"init_bbox": [1, 2, 3, 4]})

    def test_joint_tracking_mode_is_not_language_only(self):
        with self.assertRaises(AdapterConfigurationError):
            JointNLTLanguageTracker(SimpleNamespace(test_method="TRACK"))


if __name__ == "__main__":
    unittest.main()
