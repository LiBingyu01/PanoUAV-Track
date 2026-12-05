"""Protocol-sensitive checks: leakage, frame alignment, panorama seam geometry."""
import tempfile
import unittest
from pathlib import Path
import numpy as np
from PIL import Image

from pano_track.data import Sequence, load_dataset
from pano_track.inputs import ostrack_info, uvltrack_info, sam2_box, mask_to_xywh


class InputsTest(unittest.TestCase):
    def setUp(self):
        self.seq = Sequence('s', [Path('1.jpg'), Path('2.jpg')],
                            np.array([[10., 20., 30., 40.], [999., 999., 9., 9.]]),
                            'a car', np.array([True, True]), 100, 100, 'erp')

    def test_language_never_receives_bbox(self):
        self.assertEqual(uvltrack_info(self.seq, 'language'), {'language': 'a car'})
        self.seq.boxes[:] = -12345
        self.assertEqual(uvltrack_info(self.seq, 'language'), {'language': 'a car'})

    def test_vision_and_vl_prompt_fields(self):
        self.assertEqual(set(ostrack_info(self.seq)), {'init_bbox'})
        self.assertEqual(set(uvltrack_info(self.seq, 'vl')), {'language', 'init_bbox'})
        self.assertEqual(sam2_box(self.seq).tolist(), [10, 20, 40, 60])

    def test_reject_unsupported_modes(self):
        for function, mode in [(ostrack_info, 'language'), (sam2_box, 'vl')]:
            with self.assertRaises(ValueError):
                function(self.seq, mode)
        self.seq.boxes[0] = [90, 10, 20, 10]
        self.assertEqual(sam2_box(self.seq).tolist(), [0, 10, 100, 20])

    def test_planar_mask_and_empty(self):
        mask = np.zeros((10, 100), bool)
        mask[3:6, 98:] = True
        mask[3:6, :2] = True
        self.assertEqual(mask_to_xywh(mask), [0, 3, 100, 3])
        self.assertEqual(mask_to_xywh(np.zeros((10, 10))), [0, 0, 0, 0])
        self.assertEqual(mask_to_xywh(np.ones((2, 5)))[2:], [5, 2])
        single = np.zeros((10, 100), bool)
        single[4, 99] = True
        self.assertEqual(mask_to_xywh(single), [99, 4, 1, 1])

    def test_dataset_alignment_and_order(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            seq = root / 'test' / 'demo-1'
            (seq / 'img').mkdir(parents=True)
            (root / 'test' / 'list.txt').write_text('demo-1\n')
            for name in ['10.jpg', '2.jpg', '1.jpg']:
                Image.new('RGB', (100, 50)).save(seq / 'img' / name)
            (seq / 'groundtruth.txt').write_text('1,1,5,5\n2,2,5,5\n3,3,5,5\n')
            loaded = load_dataset(root, check_images=True)[0]
            self.assertEqual([p.name for p in loaded.frames], ['1.jpg', '2.jpg', '10.jpg'])
            with self.assertRaises(ValueError):
                loaded.prompt('language')
            (seq / 'groundtruth.txt').write_text('1,1,5,5\n')
            with self.assertRaises(ValueError):
                load_dataset(root)


if __name__ == '__main__':
    unittest.main()
