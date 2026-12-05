import unittest

import numpy as np

from tools.build_target_centric_perspective_test import (
    adaptive_project_bbox,
    adaptive_project_bbox_ellipse,
    erp_pixels_to_unit_sphere,
    project_unit_sphere,
    refine_projected_bbox,
    refine_projected_bbox_with_ellipse,
    render_perspective,
    unwrap_longitudes,
    wrap_to_180,
)


class TargetCentricPerspectiveTest(unittest.TestCase):
    def test_longitude_unwrap_across_erp_seam(self):
        self.assertEqual(
            unwrap_longitudes((176.0, 179.0, -179.0, -176.0)),
            (176.0, 179.0, 181.0, 184.0),
        )
        self.assertEqual(wrap_to_180(-358.0), 2.0)

    def test_camera_target_projects_to_requested_center(self):
        width, height = 1920, 960
        center_x, center_y = 1900.0, 100.0
        yaw = 360.0 * center_x / width - 180.0
        pitch = 90.0 - 180.0 * center_y / height
        point = erp_pixels_to_unit_sphere(
            np.asarray([center_x]),
            np.asarray([center_y]),
            width,
            height,
        )
        projected_x, projected_y, valid = project_unit_sphere(point, yaw, pitch)
        self.assertTrue(bool(valid[0]))
        self.assertAlmostEqual(float(projected_x[0]), 240.0, places=6)
        self.assertAlmostEqual(float(projected_y[0]), 240.0, places=6)

    def test_cross_seam_bbox_projects_tightly_and_converges(self):
        bbox, convergence, candidates = adaptive_project_bbox(
            (1890.0, 440.0, 60.0, 40.0),
            1920,
            960,
            178.125,
            3.75,
        )
        self.assertIsNotNone(bbox)
        self.assertIsNotNone(convergence)
        self.assertLess(float(convergence), 0.5)
        self.assertTrue(all(candidates[samples] is not None for samples in (64, 128, 256)))
        x, y, box_width, box_height = bbox
        self.assertLess(x, 240.0)
        self.assertGreater(x + box_width, 240.0)
        self.assertLess(y, 240.0)
        self.assertGreater(y + box_height, 240.0)

    def test_render_center_uses_same_projection_convention(self):
        height, width = 180, 360
        image = np.zeros((height, width, 3), dtype=np.uint8)
        image[89:92, 179:182] = (0, 255, 0)
        rendered = render_perspective(image, yaw_degrees=0.0, pitch_degrees=0.0)
        center_patch = rendered[239:242, 239:242, 1]
        self.assertGreater(int(center_patch.max()), 200)

    def test_guarded_corner_refinement_tightens_curved_edge(self):
        dense = (202.0782, 225.0584, 75.8435, 36.5045)
        corners = (202.0782, 237.1717, 75.8435, 24.3912)
        refined, applied, reduction = refine_projected_bbox(dense, corners)
        self.assertTrue(applied)
        self.assertAlmostEqual(refined[0], dense[0])
        self.assertGreater(refined[1], dense[1])
        self.assertAlmostEqual(refined[2], dense[2])
        self.assertGreater(reduction, 0.30)

    def test_guarded_corner_refinement_rejects_collapsed_box(self):
        dense = (4.5, 150.0, 471.0, 330.0)
        collapsed = (240.0, 330.0, 1e-10, 150.0)
        refined, applied, reduction = refine_projected_bbox(dense, collapsed)
        self.assertFalse(applied)
        self.assertEqual(refined, dense)
        self.assertEqual(reduction, 0.0)

    def test_guarded_corner_refinement_must_keep_target_center(self):
        dense = (59.1967, 182.8569, 361.6066, 152.8805)
        corners = (59.1967, 241.6930, 361.6066, 94.0444)
        refined, applied, reduction = refine_projected_bbox(dense, corners)
        self.assertFalse(applied)
        self.assertEqual(refined, dense)
        self.assertEqual(reduction, 0.0)

    def test_guarded_ellipse_refinement_removes_rotated_corner_background(self):
        current = (213.8281, 216.5050, 52.3439, 51.8829)
        dense = (213.8281, 212.9800, 52.3439, 55.4079)
        ellipse = (221.0997, 212.9799, 37.8006, 54.0401)
        refined, applied, reduction = refine_projected_bbox_with_ellipse(
            current,
            dense,
            ellipse,
        )
        self.assertTrue(applied)
        self.assertLess(refined[2], current[2])
        self.assertGreater(refined[3], current[3])
        self.assertGreater(reduction, 0.14)
        self.assertLess(refined[0], 240.0)
        self.assertGreater(refined[0] + refined[2], 240.0)

    def test_ellipse_projection_converges(self):
        bbox, convergence, candidates = adaptive_project_bbox_ellipse(
            (784.2813, 864.1515, 218.4228, 68.5175),
            1920,
            960,
            -12.47011875,
            -78.451921875,
        )
        self.assertIsNotNone(bbox)
        self.assertIsNotNone(convergence)
        self.assertLess(convergence, 0.5)
        self.assertTrue(all(candidates[value] is not None for value in (64, 128, 256)))


if __name__ == "__main__":
    unittest.main()
