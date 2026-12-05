import unittest
from types import SimpleNamespace
from unittest.mock import patch
import numpy as np
import torch

from gasa.factory import compatibility
from gasa.settings import GASAConfig, LAPSConfig, SASCConfig
compatibility()
from lib.test.tracker.dutrack import DUTrack
from lib.test.tracker.dutrack_gasa import DUTrackGASA


class TrackerTests(unittest.TestCase):
    def make_tracker(self, method='periodic_bilinear'):
        tracker = DUTrackGASA.__new__(DUTrackGASA)
        tracker.params = SimpleNamespace(search_factor=2, search_size=40,
                                         template_factor=2, template_size=40)
        tracker.cfg = SimpleNamespace(TEST=SimpleNamespace(TEMPLATE_NUMBER=100, MEMORY_THRESHOLD=1000),
                                      MODEL=SimpleNamespace(BACKBONE=SimpleNamespace(CE_LOC=[])))
        tracker.gasa = GASAConfig(LAPSConfig(enabled=False), SASCConfig(method=method))
        tracker.state = [110., 20., 20., 20.]
        tracker.his_state = tracker.state.copy()
        tracker.frame_id = 0
        tracker.device = torch.device('cpu')
        tracker.capture_views = True
        tracker.save_all_boxes = False
        tracker.z_patch_arr = np.zeros((40, 40, 3), np.uint8)
        tracker.memory_frames = [torch.zeros(1)]
        tracker.memory_masks = []
        tracker.memory_ious = []
        tracker.updata_key = False
        tracker.category = 'car'
        tracker.descript = 'a car'
        tracker.language_calls = []
        def describe(image, cls):
            tracker.language_calls.append(cls)
            return 'a moving car'
        tracker.descriptgenRefiner = describe
        tracker.calls = []
        def forward(template, search, descript):
            tracker.calls.append((tracker.network.track_query, descript))
            tracker.network.track_query = f'query-{len(tracker.calls)}'
            response = torch.zeros(1, 1, 10, 10)
            response[0, 0, 5, 5] = .9
            return [{'score_map': response, 'size_map': None, 'offset_map': None}]
        tracker.network = SimpleNamespace(forward=forward, track_query='previous',
            box_head=SimpleNamespace(cal_bbox=lambda *args: torch.tensor([[.5, .5, .5, .5]])))
        tracker.preprocessor = SimpleNamespace(process=lambda im, mask: SimpleNamespace(tensors=torch.tensor(im)))
        tracker.output_window = torch.ones(10, 10)
        return tracker

    def image(self):
        return np.tile(np.arange(120, dtype=np.uint8)[None, :, None], (80, 1, 3))

    def test_crossing_survives_memory_updates_and_next_frame(self):
        tr = self.make_tracker()
        for _ in range(2):
            self.assertEqual(tr.track(self.image())['target_bbox'], [110., 20., 20., 20.])
        self.assertEqual(len(tr.memory_frames), 3)
        self.assertEqual(tr.language_calls, ['car'])
        self.assertEqual(tr.calls[1][1], [['a moving car']])
        # Native constant template centered at x=0, not outside the image at W.
        self.assertEqual(tr.memory_frames[-1][:, :20].sum(), 0)
        self.assertGreater(tr.memory_frames[-1][:, 20:].sum(), 0)

    def test_dual_candidates_share_previous_query_commit_only_winner(self):
        tr = self.make_tracker('dual_view')
        with patch('lib.test.tracker.dutrack_gasa.select_candidate', return_value=(0, 'test-original')):
            tr.track(self.image())
        self.assertEqual([call[0] for call in tr.calls], ['previous', 'previous'])
        self.assertEqual(tr.network.track_query, 'query-1')
        self.assertEqual(len(tr.memory_frames), 2)

    def test_single_view_updates_query_once(self):
        tr = self.make_tracker()
        tr.track(self.image())
        self.assertEqual(len(tr.calls), 1)
        self.assertEqual(tr.network.track_query, 'query-1')

    def test_initialize_clears_temporal_history(self):
        tr = self.make_tracker()
        tr.memory_ious = [torch.ones(1)]
        with patch.object(DUTrack, 'initialize') as native:
            tr.initialize(self.image(), {'init_bbox': [20, 20, 10, 10], 'class': 'bus'})
            native.assert_called_once()
        self.assertIsNone(tr.network.track_query)
        self.assertEqual(tr.category, 'bus')
        self.assertEqual(tr.memory_ious, [])


if __name__ == '__main__':
    unittest.main()
