"""Exercise the native output merge without importing its CUDA-only package."""

import ast
from pathlib import Path
import unittest


class Sam3OutputCacheTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        path = Path(__file__).resolve().parents[1] / (
            "models/04_foundation/SAM3.1/sam3/model/sam3_multiplex_tracking.py"
        )
        tree = ast.parse(path.read_text())
        method = next(node for node in ast.walk(tree)
                      if isinstance(node, ast.FunctionDef) and node.name == "_build_sam2_output")
        namespace = {}
        exec(compile(ast.Module(body=[method], type_ignores=[]), str(path), "exec"), namespace)
        cls.merge = staticmethod(namespace["_build_sam2_output"])

    def test_new_frame_keeps_fresh_instance_mask(self):
        state = {"cached_frame_outputs": {}}
        mask = object()
        self.assertEqual(self.merge(None, state, 8, {1: mask}), {1: mask})

    def test_existing_frame_retains_other_objects_and_replaces_refined_mask(self):
        old, other, refined = object(), object(), object()
        state = {"cached_frame_outputs": {0: {1: old, 2: other}}}
        self.assertEqual(self.merge(None, state, 0, {1: refined}), {1: refined, 2: other})
        self.assertIs(state["cached_frame_outputs"][0][1], old)

    def test_absent_frame_without_new_masks_is_empty(self):
        self.assertEqual(self.merge(None, {"cached_frame_outputs": {}}, 8), {})


if __name__ == "__main__":
    unittest.main()
