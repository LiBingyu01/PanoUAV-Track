import unittest
import numpy as np
from putrack.settings import PUTrackConfig, LAPSConfig, SASCConfig, load_config
from putrack.laps import expansion
from putrack.sasc import search_geometry, sample_search, select_candidate
from putrack.factory import compatibility
compatibility()
from lib.train.data.processing_utils import sample_target


class GeometryTests(unittest.TestCase):
    def setUp(self):
        self.image = np.tile(np.arange(120, dtype=np.uint8)[None, :, None], (80, 1, 3))

    def test_laps_switch_fixed_and_latitude(self):
        off = LAPSConfig(enabled=False, alpha_max=2.)
        self.assertEqual(expansion(0, 100, off)['alpha'], 1)
        fixed = LAPSConfig(strategy='fixed', fixed_alpha=1.4)
        self.assertEqual(expansion(0, 100, fixed)['alpha'], expansion(50, 100, fixed)['alpha'])
        adaptive = LAPSConfig(alpha_max=1.75)
        self.assertEqual(expansion(50, 100, adaptive)['alpha'], 1)
        self.assertEqual(expansion(0, 100, adaptive)['alpha'], 1.75)
        self.assertAlmostEqual(expansion(20, 100, adaptive)['alpha'], expansion(80, 100, adaptive)['alpha'])

    def test_strict_parameters_and_overrides(self):
        for value in ({'laps': {'enabled': 'false'}}, {'laps': {'alpha_max': .9}},
                      {'laps': {'epsilon': 0}}, {'sasc': {'method': 'typo'}}, {'laps': {'typo': 1}}):
            with self.assertRaises((ValueError, TypeError)):
                PUTrackConfig.from_dict(value)
        c = load_config(overrides=['laps.enabled=false', 'sasc.enabled=false', 'laps.alpha_max=2.0'])
        self.assertFalse(c.laps.enabled)
        self.assertFalse(c.sasc.enabled)
        self.assertEqual(c.laps.alpha_max, 2.)

    def test_s0_is_original_crop_and_mask(self):
        for state in ([0, 0, 20, 20], [100, 60, 20, 20], [41.25, 28.7, 18.9, 12.4]):
            g = search_geometry(state, self.image.shape, 4, 47)
            original, scale, mask = sample_target(self.image, list(state), 4, output_sz=47)
            view = sample_search(self.image, g, 'constant')
            np.testing.assert_array_equal(view.patch, original)
            np.testing.assert_array_equal(view.mask, mask)
            self.assertEqual(g.rx, scale)

    def test_periodic_search_is_one_contiguous_crop(self):
        g = search_geometry([110, 20, 20, 20], self.image.shape, 2, 40)
        v = sample_search(self.image, g)
        np.testing.assert_array_equal(v.patch[0, :, 0], list(range(100, 120))+list(range(20)))
        self.assertFalse(v.mask.any())
        self.assertEqual(v.map_box([20,20,20,20]), [110,20,20,20])
        self.assertEqual(g.cx, 0)

    def test_border_replication_reflection_and_constant_differ(self):
        g = search_geometry([0,20,20,20], self.image.shape, 2, 40)
        a,b,c = [sample_search(self.image,g,m).patch[0,:,0] for m in ('constant','replicate','reflection')]
        np.testing.assert_array_equal(a[:10], np.zeros(10))
        np.testing.assert_array_equal(b[:10], np.zeros(10))
        np.testing.assert_array_equal(c[:10], range(10,0,-1))
        g = search_geometry([100,20,20,20], self.image.shape, 2, 40)
        b = sample_search(self.image,g,'replicate').patch[0,:,0]
        np.testing.assert_array_equal(b[-10:], np.full(10,119))

    def test_nearest_and_bilinear_really_differ(self):
        g = search_geometry([100,20,20,20], self.image.shape, 2, 27)
        n = sample_search(self.image,g,'periodic_nearest')
        b = sample_search(self.image,g,'periodic_bilinear')
        self.assertFalse(np.array_equal(n.patch,b.patch))
        self.assertEqual(n.map_box([13.5,13.5,9,9]), b.map_box([13.5,13.5,9,9]))

    def test_no_vertical_wrap_even_beyond_pole(self):
        image = self.image.copy();image[-1] = 255
        g = search_geometry([0,0,20,20], image.shape, 2, 40)
        for method in ('periodic_nearest','periodic_bilinear','replicate','reflection'):
            v = sample_search(image,g,method)
            self.assertTrue(v.mask[:10].all())
            self.assertEqual(v.patch[:10].sum(),0)

    def test_wide_crop_multiple_revolutions(self):
        g = search_geometry([105,20,20,20], self.image.shape, 2, 360, alpha=9)
        v = sample_search(self.image,g,'periodic_nearest')
        expected=(g.x1+np.arange(360))%120
        np.testing.assert_array_equal(v.patch[180,:,0],expected)
        box=v.map_box([180,180,330,90])
        self.assertLessEqual(box[2],120)
        self.assertTrue(0<=box[0]<120)

    def test_anisotropic_inverse_matches_integer_periodic_geometry(self):
        g=search_geometry([110,20,20,20],self.image.shape,2,64,alpha=1.5)
        v=sample_search(self.image,g)
        pred=[30*g.rx,20*g.ry,20*g.rx,20*g.ry]
        np.testing.assert_allclose(v.map_box(pred),[110,20,20,20])

    def test_dual_selection_can_choose_either_view(self):
        def candidate(psr,support):return {'quality':{'psr':psr,'support':support}}
        cfg=SASCConfig(dual_psr_margin=1.)
        self.assertEqual(select_candidate(candidate(4,1),candidate(7,1),cfg)[0],1)
        self.assertEqual(select_candidate(candidate(7,1),candidate(4,1),cfg)[0],0)
        self.assertEqual(select_candidate(candidate(7,1),candidate(7.5,1),cfg)[0],0)
        self.assertEqual(select_candidate(candidate(30,.1),candidate(3,1),cfg)[0],1)
        self.assertEqual(select_candidate(candidate(3,1),candidate(30,.1),cfg)[0],0)

    def test_bfov_official_reprojection_and_inverse(self):
        from third_party.vot360.omni import OmniCam, OmniImage
        from third_party.vot360.utils import Bfov
        for state in ([110,20,20,20],[20,0,20,20],[20,60,20,20]):
            g=search_geometry(state,self.image.shape,2,40)
            view=sample_search(self.image,g,'bfov')
            cam,u,v,definition=view.bfov_context
            bfov=Bfov(definition['clon'],definition['clat'],definition['fov_h'],definition['fov_v'])
            official,ou,ov=cam.crop_bfov(self.image,bfov,num_sample_h=40,num_sample_v=40)
            np.testing.assert_array_equal(official,view.patch)
            box=view.map_box([20,20,20,20])
            self.assertTrue(np.isfinite(box).all())
            self.assertTrue(0<=box[0]<120 and 0<=box[1]<80)
            self.assertTrue(0<box[2]<=120 and 0<box[3]<=80)


if __name__=='__main__': unittest.main()
