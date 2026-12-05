from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image

from pano_track.adapters.base import _read_rgb


class FrameReadTest(unittest.TestCase):
    def test_transient_missing_frame_is_retried_without_substitution(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "frame.png"
            pixels = np.full((3, 5, 3), [21, 42, 63], dtype=np.uint8)
            Image.fromarray(pixels).save(path)
            original = Image.open
            calls = []

            def flaky_open(value):
                calls.append(value)
                if len(calls) == 1:
                    raise FileNotFoundError(value)
                return original(value)

            with patch("pano_track.adapters.base.Image.open", side_effect=flaky_open), patch("pano_track.adapters.base.time.sleep"):
                np.testing.assert_array_equal(_read_rgb(path), pixels)
            self.assertEqual(calls, [path, path])

    def test_persistent_missing_frame_fails(self):
        with patch("pano_track.adapters.base.Image.open", side_effect=FileNotFoundError), patch("pano_track.adapters.base.time.sleep"):
            with self.assertRaises(FileNotFoundError):
                _read_rgb(Path("missing.jpg"))


if __name__ == "__main__":
    unittest.main()
