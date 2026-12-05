"""Regression checks for accidental panorama enhancement and stale run reuse."""
import io
import json
import os
from pathlib import Path
import runpy
import subprocess
import sys
import tempfile
import unittest
from types import SimpleNamespace, ModuleType
from unittest.mock import patch

import numpy as np
from PIL import Image
import torch

from pano_track.benchmark import BoxSegment, FrameGroundTruth
from pano_track.adapters.base import _prediction_or_none, _mask_to_segments
from pano_track.adapters.sam_native import _SAM2VideoRunner
from pano_track.native_protocol import annotation_box

ROOT = Path(__file__).resolve().parents[1]
DTP = ROOT / 'models/01_visual/DTPTrack'


class NativeProtocolTest(unittest.TestCase):
    def test_edge_predictions_clip_without_wrapping_to_opposite_side(self):
        result = _prediction_or_none({'bbox': [98, 2, 8, 4]}, 100, 50)
        self.assertEqual(result.bbox, (98., 2., 2., 4.))
        self.assertEqual(result.segments, (result.bbox,))
        self.assertIsNone(_prediction_or_none({'bbox': [102, 2, 8, 4]}, 100, 50))
        self.assertEqual(_prediction_or_none({'bbox': [-3, 2, 8, 4]}, 100, 50).bbox,
                         (0., 2., 5., 4.))

    def test_mask_bbox_contains_all_disconnected_parts(self):
        mask = np.zeros((8, 100), dtype=bool)
        mask[1, 0] = mask[6, 99] = mask[3, 50] = True
        self.assertEqual(_mask_to_segments(mask), ((0., 1., 100., 6.),))

    def test_ordinary_initialization_and_seam_initialization(self):
        self.assertEqual(annotation_box((10, 2, 8, 4), 100, 50), (10., 2., 8., 4.))
        self.assertEqual(annotation_box((98, 2, 8, 4), 100, 50), (0., 2., 100., 4.))

    def test_sam2_uses_one_native_box_and_never_mask_prompt(self):
        class Predictor:
            def init_state(self, **kwargs):
                return {}

            def add_new_mask(self, **kwargs):
                raise AssertionError('Mask prompts are not native box tracking')

            def add_new_points_or_box(self, **kwargs):
                np.testing.assert_array_equal(kwargs['box'], [0, 1, 10, 3])
                assert kwargs['obj_id'] == 1
                self.called = True
                return 0, [1], torch.ones((1, 1, 6, 10))

            def propagate_in_video(self, state, start_frame_idx):
                yield 1, [1], torch.ones((1, 1, 6, 10))

            def reset_state(self, state):
                self.reset = True

        task = SimpleNamespace(init_bbox=(8, 1, 4, 2), width=10, height=6,
                               frame_dir=Path('/unused'), init_frame=1, frames=(1, 2))
        predictor = Predictor()
        result = _SAM2VideoRunner(predictor).predict_task(task)
        self.assertTrue(predictor.called and predictor.reset)
        self.assertEqual(len(result), 2)
        self.assertTrue(all(r['mask'].shape == (6, 10) for r in result))

    def test_dtp_dataset_preserves_size_and_ignores_old_center_switch(self):
        seed_module = ModuleType('trackit.datasets.common.seed')
        seed_module.BaseSeed = object
        with patch.dict(sys.modules, {'trackit.datasets.common.seed': seed_module}):
            cls = runpy.run_path(str(DTP / 'trackit/datasets/SOT/datasets/PanoUAV.py'))['PanoUAV_Seed']
        seed = cls.__new__(cls)
        seed.data_split, seed.root_path = ('test',), '/unused'
        gt = FrameGroundTruth(1, (
            BoxSegment((8., 1., 2., 2.), True, False, True, 0),
            BoxSegment((0., 1., 2., 2.), True, False, True, 1)))
        task = SimpleNamespace(task_id='light/a/track-1', caption='car',
                               frames=(Path('/original.png'),), ground_truth=(gt,), width=10, height=6)

        class Constructor:
            def __enter__(self): return self
            def __exit__(self, *args): pass
            def new_sequence(self): return self
            def new_frame(self): return self
            def set_total_number_of_sequences(self, n): self.count = n
            def set_bounding_box_format(self, fmt): self.format = fmt
            def set_name(self, name): pass
            def set_object_attribute(self, *args): pass
            def set_path(self, path, image_size): self.path, self.size = path, image_size
            def set_bounding_box(self, box, validity): self.box, self.valid = box, validity
            def set_attribute(self, *args): raise AssertionError('No circular decoder flags allowed')

        constructor = Constructor()
        with patch('pano_track.benchmark.iter_final_tasks', return_value=iter([task])), \
                patch.dict(os.environ, {'PANO_UAV_CENTER_TARGETS': '1',
                                        'PANO_UAV_MAX_TASKS': '', 'PANO_UAV_MIN_VISIBLE_FRAMES': '0'}):
            seed.construct(constructor)
        self.assertEqual(constructor.size, (10, 6))
        self.assertEqual(constructor.path, '/original.png')
        self.assertEqual(constructor.box, (0., 1., 10., 3.))

    def test_dtp_decoder_keeps_original_pixels_even_with_legacy_frame_attributes(self):
        source_module = ModuleType('trackit.data.source')
        source_module._TrackingDataset_BaseFrame = object
        image_module = ModuleType('trackit.miscellanies.image.io')
        image_module.decode_image_with_auto_retry = lambda raw, path: np.asarray(Image.open(io.BytesIO(raw)))
        with patch.dict(sys.modules, {'trackit.data.source': source_module,
                                     'trackit.miscellanies.image.io': image_module}):
            decode = runpy.run_path(str(DTP / 'trackit/data/utils/frame_decode.py'))['get_frame_decoder']
        original = np.arange(6 * 10 * 3, dtype=np.uint8).reshape(6, 10, 3)
        with tempfile.TemporaryDirectory() as tmp:
            image_path = Path(tmp) / 'image.png'
            Image.fromarray(original).save(image_path)
            frame = SimpleNamespace(is_file_backed=lambda: True,
                                    get_frame_file_path=lambda: str(image_path),
                                    get_frame=lambda: original,
                                    has_attribute=lambda key: True,
                                    get_attribute=lambda key: 4)
            for prefetch in (True, False):
                np.testing.assert_array_equal(decode(frame, prefetch)(), original)

    def test_trackit_guard_refuses_unmarked_old_run(self):
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            checkpoint = directory / 'weight'
            checkpoint.write_bytes(b'fake')
            run = directory / 'run'
            command = [sys.executable, str(ROOT / 'scripts/trackit_run_guard.py'),
                       '--run-root', str(run), '--checkpoint', str(checkpoint),
                       '--data-root', str(directory), '--phase', 'test']
            run.mkdir()
            (run / 'old-result').write_text('historical')
            result = subprocess.run(command, capture_output=True, text=True)
            self.assertNotEqual(result.returncode, 0)
            self.assertIn('unmarked historical', result.stderr)
            (run / 'old-result').unlink()
            subprocess.run(command, check=True, capture_output=True)
            self.assertEqual(json.loads((run / 'native_protocol.json').read_text())
                             ['inference_config']['protocol'], 'source-planar-v1')
            subprocess.run(command, check=True, capture_output=True)
            checkpoint.write_bytes(b'changed')
            self.assertNotEqual(subprocess.run(command, capture_output=True).returncode, 0)

    def test_ltr_training_guard_rejects_old_recovery(self):
        from pano_track.native_protocol import guard_training_run
        with tempfile.TemporaryDirectory() as tmp:
            run = Path(tmp) / 'run'
            run.mkdir()
            old = run / 'checkpoint.pth'
            old.write_bytes(b'old')
            with self.assertRaisesRegex(RuntimeError, 'unmarked historical'):
                guard_training_run(run, tmp, 'OSTrack', 'baseline')
            old.unlink()
            guard_training_run(run, tmp, 'OSTrack', 'baseline')
            guard_training_run(run, tmp, 'OSTrack', 'baseline')
            with self.assertRaisesRegex(RuntimeError, 'incompatible'):
                guard_training_run(run, tmp, 'MCITrack', 'baseline')

    def test_all_families_record_protocol_and_refuse_legacy_resume(self):
        from scripts import run_model_adapter as cli
        from pano_track.experiment import InferenceTask
        task = InferenceTask('test', 'light', 'unit', 1, 'car', 'a car', 1,
                             (8., 1., 4., 2.), (Path('/unused'),), 10, 6, 'equirectangular')
        runner = SimpleNamespace(predict=lambda prompt, split: ([None], 0.1))
        with tempfile.TemporaryDirectory() as tmp:
            checkpoint = Path(tmp) / 'fake-weight'
            checkpoint.write_bytes(b'fake')
            for model, mode in [('MCITrack', 'vision'), ('JointNLT', 'language'),
                                ('SAM2.1', 'vision'), ('SAM3.1', 'vl')]:
                with self.subTest(model=model):
                    output = Path(tmp) / (model + '.json')
                    args = ['run_model_adapter', '--model', model, '--mode', mode,
                            '--native-factory', 'fake:build', '--checkpoint', str(checkpoint),
                            '--data-root', tmp, '--out', str(output), '--dataset-signature', 'test']
                    with patch.object(cli, 'final_tasks', return_value=(task,)), \
                            patch.object(cli, '_load_factory', return_value=lambda: None), \
                            patch.object(cli, 'build_model_adapter', return_value=runner), \
                            patch('sys.stdout', new_callable=io.StringIO):
                        with patch.object(sys, 'argv', args): cli.main()
                        document = json.loads(output.read_text())
                        self.assertEqual(document['inference_config']['protocol'], 'source-planar-v1')
                        with patch.object(sys, 'argv', args + ['--resume']): cli.main()
                        document.pop('inference_config')
                        output.write_text(json.dumps(document))
                        with patch.object(sys, 'argv', args + ['--resume']), \
                                self.assertRaisesRegex(SystemExit, 'incompatible partial shard'):
                            cli.main()


if __name__ == '__main__':
    unittest.main()
