import unittest
from types import SimpleNamespace
import numpy as np
import torch
from putrack.factory import compatibility
from putrack.settings import PUTrackConfig,LAPSConfig,SASCConfig
compatibility()
from lib.test.tracker.putrack import PUTrack


class TrackerTests(unittest.TestCase):
    def make_tracker(self, method, state, enabled=True, laps=False):
        tracker=PUTrack.__new__(PUTrack)
        tracker.params=SimpleNamespace(search_factor=2,search_size=40)
        tracker.putrack=PUTrackConfig(LAPSConfig(enabled=laps),SASCConfig(enabled=enabled,method=method))
        tracker.state=list(state);tracker.frame_id=0;tracker.device=torch.device('cpu')
        tracker.capture_views=True;tracker.save_all_boxes=True;tracker.z_patch_arr=np.zeros((20,20,3),np.uint8)
        tracker.z_dict1=SimpleNamespace(tensors=None);tracker.box_mask_z=None
        tracker.calls=[]
        def forward(template,search,ce_template_mask):
            tracker.calls.append(search.copy())
            score=torch.zeros((1,1,10,10));score[0,0,5,5]=.9
            return {'score_map':score,'size_map':None,'offset_map':None}
        tracker.network=SimpleNamespace(forward=forward,box_head=SimpleNamespace(
            cal_bbox=lambda *args:torch.tensor([[.5,.5,.5,.5]])))
        tracker.preprocessor=SimpleNamespace(process=lambda image,mask:SimpleNamespace(tensors=image))
        tracker.output_window=torch.ones((10,10))
        return tracker

    def image(self):return np.tile(np.arange(120,dtype=np.uint8)[None,:,None],(80,1,3))

    def test_s0_through_s5_one_forward(self):
        for method in ('constant','replicate','reflection','periodic_nearest','periodic_bilinear','bfov'):
            tr=self.make_tracker(method,[110,20,20,20])
            result=tr.track(self.image(),{'gt_bbox':[999,999,1,1]})
            self.assertEqual(len(tr.calls),1)
            self.assertEqual(tr.last_diagnostic['forward_calls'],1)
            self.assertTrue(np.isfinite(result['target_bbox']).all())

    def test_periodic_preserves_crossing_between_frames(self):
        tr=self.make_tracker('periodic_bilinear',[110,20,20,20])
        self.assertEqual(tr.track(self.image())['target_bbox'],[110,20,20,20])
        self.assertEqual(tr.track(self.image())['target_bbox'],[110,20,20,20])
        self.assertEqual(len(tr.calls),2)
        self.assertIn('padding_reference',tr.last_views)

    def test_dual_only_runs_twice_on_risk_frames(self):
        tr=self.make_tracker('dual_view',[110,20,20,20])
        tr.track(self.image())
        self.assertEqual(len(tr.calls),2)
        self.assertEqual(tr.last_diagnostic['selected_view'],0)  # supported PSR tie retains original
        tr=self.make_tracker('dual_view',[40,20,20,20])
        tr.track(self.image());self.assertEqual(len(tr.calls),1)

    def test_dual_identical_black_crops_skip_second_forward(self):
        tr=self.make_tracker('dual_view',[110,20,20,20])
        tr.track(np.zeros((80,120,3),np.uint8))
        self.assertEqual(len(tr.calls),1)
        self.assertEqual(tr.last_diagnostic['selection_reason'],'no_distinct_valid_second_view')

    def test_sasc_disabled_overrides_requested_method(self):
        tr=self.make_tracker('dual_view',[110,20,20,20],enabled=False,laps=True)
        tr.track(self.image())
        self.assertEqual(len(tr.calls),1)
        self.assertEqual(tr.last_diagnostic['method'],'constant')
        self.assertFalse(tr.last_diagnostic['periodic_sampling'])

    def test_visual_reference_does_not_affect_prediction(self):
        a=self.make_tracker('periodic_bilinear',[110,20,20,20])
        b=self.make_tracker('periodic_bilinear',[110,20,20,20]);b.capture_views=False
        self.assertEqual(a.track(self.image()),b.track(self.image()))
        self.assertEqual(len(a.calls),len(b.calls))
        self.assertIsNone(b.last_views)


if __name__=='__main__': unittest.main()
