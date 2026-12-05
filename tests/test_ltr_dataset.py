from pathlib import Path
import tempfile
import unittest

import numpy as np
from PIL import Image

from pano_track.benchmark import BoxSegment, FrameGroundTruth, TrackingTask
from pano_track.ltr_dataset import PanoUAVLTRDataset


class LTRDatasetTest(unittest.TestCase):
    def test_seam_training_frame_is_original_and_box_is_planar(self):
        with tempfile.TemporaryDirectory() as tmp:
            frame_path = Path(tmp) / "00001.jpg"
            Image.fromarray(np.zeros((5, 8, 3), dtype=np.uint8)).save(frame_path)
            ground_truth = FrameGroundTruth(
                frame_id=1,
                segments=(
                    BoxSegment((6.0, 1.0, 2.0, 2.0), True, False, True, 0),
                    BoxSegment((0.0, 1.0, 2.0, 2.0), True, False, True, 1),
                ),
            )
            task = TrackingTask(
                split="train",
                domain="light",
                sequence_name="seam",
                track_id=1,
                category="car",
                caption="a car at the seam",
                init_frame=1,
                init_bbox=(6.0, 1.0, 4.0, 2.0),
                frames=(frame_path,),
                ground_truth=(ground_truth,),
                width=8,
                height=5,
                projection="equirectangular",
                annotation_dir=Path(tmp),
            )
            dataset = PanoUAVLTRDataset(
                Path(tmp),
                "train",
                lambda path: np.asarray(Image.open(path).convert("RGB")),
                tasks=(task,),
            )
            frames, annotations, metadata = dataset.get_frames(0, [0])
            self.assertEqual(frames[0].shape, (5, 8, 3))
            self.assertEqual(annotations["bbox"][0].tolist(), [0.0, 1.0, 8.0, 2.0])
            self.assertEqual(metadata["language_description"], task.caption)

    def test_training_does_not_roll_or_tile_pixels(self):
        with tempfile.TemporaryDirectory() as tmp:
            frame_path = Path(tmp) / "00001.png"
            source = np.broadcast_to(np.arange(8, dtype=np.uint8)[None, :, None], (5, 8, 3)).copy()
            Image.fromarray(source).save(frame_path)
            gt = FrameGroundTruth(1, (BoxSegment((6., 1., 2., 2.), True, False, False, 0),))
            task = TrackingTask(
                split="train", domain="light", sequence_name="edge", track_id=1,
                category="car", caption="a car", init_frame=1, init_bbox=(6., 1., 2., 2.),
                frames=(frame_path,), ground_truth=(gt,), width=8, height=5,
                projection="equirectangular", annotation_dir=Path(tmp))
            dataset = PanoUAVLTRDataset(Path(tmp), "train", lambda p: np.asarray(Image.open(p)), tasks=(task,))
            frames, annotations, _ = dataset.get_frames(0, [0])
            np.testing.assert_array_equal(frames[0], source)
            self.assertEqual(annotations["bbox"][0].tolist(), [6., 1., 2., 2.])
            self.assertEqual(dataset.get_path(0, [0]), [str(frame_path)])


if __name__ == "__main__":
    unittest.main()
