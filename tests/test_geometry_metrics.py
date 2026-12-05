import unittest
from pathlib import Path

import numpy as np

from pano_track.benchmark import BoxSegment, FrameGroundTruth, TrackingTask
from pano_track.geometry import (
    circular_iou,
    segments_area,
    split_circular_bbox,
)
from pano_track.metrics import (
    DEFAULT_IOU_THRESHOLDS,
    DEFAULT_NORM_THRESHOLDS,
    _precision_auc,
    _success_auc,
    evaluate_task,
)


class GeometryMetricsTest(unittest.TestCase):
    def make_task(self, seam=False):
        if seam:
            first = FrameGroundTruth(1, (
                BoxSegment((98.0, 10.0, 2.0, 10.0), True, False, True, 0),
                BoxSegment((0.0, 10.0, 4.0, 10.0), True, False, True, 1),
            ))
            second = FrameGroundTruth(2, (
                BoxSegment((99.0, 10.0, 1.0, 10.0), True, False, True, 0),
                BoxSegment((0.0, 10.0, 5.0, 10.0), True, False, True, 1),
            ))
            init_bbox = (98.0, 10.0, 6.0, 10.0)
        else:
            first = FrameGroundTruth(1, (BoxSegment((10.0, 10.0, 10.0, 10.0), True, False, False, 0),))
            second = FrameGroundTruth(2, (BoxSegment((11.0, 10.0, 10.0, 10.0), True, False, False, 0),))
            init_bbox = (10.0, 10.0, 10.0, 10.0)
        return TrackingTask(
            split="test", domain="light", sequence_name="unit", track_id=1,
            category="car", caption="a car", init_frame=1, init_bbox=init_bbox,
            frames=(Path("1.jpg"), Path("2.jpg")), ground_truth=(first, second),
            width=100, height=50, projection="equirectangular", annotation_dir=Path("."),
        )

    def test_both_prediction_and_gt_can_cross_seam(self):
        self.assertEqual(split_circular_bbox((98, 10, 8, 10), 100), ((98.0, 10.0, 2.0, 10.0), (0.0, 10.0, 6.0, 10.0)))
        self.assertAlmostEqual(circular_iou((98, 10, 8, 10), ((98, 10, 2, 10), (0, 10, 6, 10)), 100), 1.0)

    def test_all_four_circular_iou_combinations(self):
        self.assertAlmostEqual(circular_iou((10, 0, 20, 10), (10, 0, 20, 10), 100), 1.0)
        self.assertAlmostEqual(circular_iou((0, 0, 10, 10), (90, 0, 20, 10), 100), 0.5)
        self.assertAlmostEqual(circular_iou((95, 0, 10, 10), (0, 0, 10, 10), 100), 1.0 / 3.0)
        self.assertAlmostEqual(circular_iou((98, 0, 10, 10), (95, 0, 10, 10), 100), 7.0 / 13.0)

    def test_segment_union_does_not_double_count_overlaps(self):
        segments = ((0, 0, 10, 10), (5, 5, 10, 10))
        self.assertAlmostEqual(segments_area(segments, width=100, height=50), 175.0)
        self.assertAlmostEqual(circular_iou(segments, segments, 100, 50), 1.0)

    def test_exact_seam_prediction_scores_perfectly(self):
        task = self.make_task(seam=True)
        result = evaluate_task(task, [{"bbox": [98, 10, 6, 10]}, {"bbox": [99, 10, 6, 10]}])
        self.assertEqual(result.gsr05, 1.0)
        self.assertEqual(result.auc, 100.0)
        self.assertEqual(result.pnorm, 100.0)
        self.assertEqual(result.pang, 100.0)
        self.assertEqual(result.tracking_frames, 1)
        self.assertIsNone(evaluate_task(task, [{"bbox": [98, 10, 6, 10]}, {"bbox": [99, 10, 6, 10]}], mode="vision").gsr05)



    def test_missing_prediction_is_counted_as_failure(self):
        task = self.make_task(seam=False)
        missing = evaluate_task(task, [{"bbox": [10, 10, 10, 10]}, None])
        self.assertEqual(missing.tracking_frames, 1)
        self.assertEqual(missing.auc, 0.0)
        self.assertEqual(missing.pnorm, 0.0)
        self.assertEqual(missing.pang, 0.0)

    def test_initialization_frame_is_excluded_from_tracking_metrics(self):
        task = self.make_task(seam=False)
        result = evaluate_task(
            task,
            [{"bbox": [60, 30, 10, 10]}, {"bbox": [11, 10, 10, 10]}],
            mode="vision",
        )
        self.assertEqual(result.auc, 100.0)
        self.assertEqual(result.pnorm, 100.0)
        self.assertEqual(result.pang, 100.0)
        self.assertEqual(result.tracking_frames, 1)

    def test_success_auc_is_trapezoidal_integral_over_zero_to_one(self):
        overlaps = np.asarray([0.2, 0.55, 0.9])
        success = np.asarray([
            np.mean(overlaps > threshold) if threshold <= 0 else np.mean(overlaps >= threshold)
            for threshold in DEFAULT_IOU_THRESHOLDS
        ])
        integrate = getattr(np, "trapezoid", None) or np.trapz
        expected = float(integrate(success, DEFAULT_IOU_THRESHOLDS) * 100.0)
        self.assertAlmostEqual(_success_auc(overlaps), expected)

        errors = np.asarray([0.0, 0.1, 0.4])
        precision = np.asarray([
            np.mean(errors <= threshold) for threshold in DEFAULT_NORM_THRESHOLDS
        ])
        expected_precision = float(
            integrate(precision, DEFAULT_NORM_THRESHOLDS)
            / DEFAULT_NORM_THRESHOLDS[-1]
            * 100.0
        )
        self.assertAlmostEqual(_precision_auc(errors), expected_precision)




if __name__ == "__main__":
    unittest.main()
