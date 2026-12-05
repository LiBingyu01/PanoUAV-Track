import importlib.util
from pathlib import Path
import unittest


ROOT = Path(__file__).resolve().parents[1]


def _load(name, relative_path):
    spec = importlib.util.spec_from_file_location(name, ROOT / relative_path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


class SplitGroupingTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.propose = _load(
            "propose_splits_for_test",
            "scripts/create_final_v2_split.py",
        )
        cls.apply = _load(
            "apply_splits_for_test",
            "scripts/create_final_v2_split.py",
        )

    def test_numbered_recording_fragments_share_one_source_group(self):
        examples = (
            ("light", "DJI_light_0721_55-1", "DJI_light_0721_55-2"),
            ("light", "VID_20260730_123118_252-1", "VID_20260730_123118_252-2"),
            ("light", "DJI_light_0721_55-1", "DJI_light_0721_55__kf000017"),
            ("light", "DJI_light_0721_clip1_2", "DJI_light_0721_clip3"),
        )
        for domain, first, second in examples:
            with self.subTest(first=first, second=second):
                expected = self.propose.source_group(domain, first)
                self.assertEqual(expected, self.propose.source_group(domain, second))
                self.assertEqual(expected, self.apply.source_group(domain, first))
                self.assertEqual(expected, self.apply.source_group(domain, second))


if __name__ == "__main__":
    unittest.main()
