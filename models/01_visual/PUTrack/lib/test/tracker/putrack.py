"""PUTrack with independently configurable LAPS and SASC search processing."""
import time
import numpy as np
import torch
from lib.models.putrack import build_putrack
from lib.test.tracker.basetracker import BaseTracker
from lib.test.tracker.data_utils import Preprocessor
from lib.test.utils.hann import hann2d
from lib.train.data.processing_utils import sample_target
from lib.utils.box_ops import clip_box
from lib.utils.ce_utils import generate_mask_cond
from putrack.settings import PUTrackConfig
from putrack.laps import expansion
from putrack.sasc import search_geometry, sample_search, candidate_quality, select_candidate


class PUTrack(BaseTracker):
    def __init__(self, params, dataset_name='PanoUAV'):
        super().__init__(params)
        self.cfg = params.cfg
        raw = getattr(params, 'putrack', PUTrackConfig())
        self.putrack = raw if isinstance(raw, PUTrackConfig) else PUTrackConfig.from_dict(raw)
        self.device = torch.device(getattr(params, 'device', 'cuda'))
        self.network = build_putrack(params.cfg, training=False)
        self.network.load_state_dict(torch.load(params.checkpoint, map_location='cpu', weights_only=False)['net'], strict=True)
        self.network = self.network.to(self.device).eval()
        self.preprocessor = Preprocessor(self.device)
        size = self.cfg.TEST.SEARCH_SIZE // self.cfg.MODEL.BACKBONE.STRIDE
        self.output_window = hann2d(torch.tensor([size, size]).long(), centered=True).to(self.device)
        self.save_all_boxes = getattr(params, 'save_all_boxes', False)
        self.capture_views = False
        self.last_views = None
        self.last_diagnostic = {}
        self.state = None
        self.frame_id = 0

    def initialize(self, image, info):
        # All ablations use the SAME unmodified original template.
        patch, scale, mask = sample_target(image, list(info['init_bbox']),
            self.params.template_factor, output_sz=self.params.template_size)
        self.z_patch_arr = patch
        self.z_dict1 = self.preprocessor.process(patch, mask)
        self.box_mask_z = None
        if self.cfg.MODEL.BACKBONE.CE_LOC:
            bbox = self.transform_bbox_to_crop(info['init_bbox'], scale, self.device).squeeze(1)
            self.box_mask_z = generate_mask_cond(self.cfg, 1, self.device, bbox)
        self.state = list(info['init_bbox'])
        self.frame_id = 0
        self.last_diagnostic, self.last_views = {}, None
        if self.save_all_boxes:
            return {'all_boxes': self.state * self.cfg.MODEL.NUM_OBJECT_QUERIES}

    def synchronize(self):
        if self.device.type == 'cuda':
            torch.cuda.synchronize(self.device)

    def _forward_search(self, view):
        self.synchronize()
        started = time.perf_counter()
        search = self.preprocessor.process(view.patch, view.mask)
        with torch.inference_mode():
            output = self.network.forward(template=self.z_dict1.tensors, search=search.tensors,
                                          ce_template_mask=self.box_mask_z)
            response = self.output_window * output['score_map']
            boxes = self.network.box_head.cal_bbox(response, output['size_map'], output['offset_map']).view(-1, 4)
            pixel_box = (boxes.mean(dim=0) * self.params.search_size).tolist()
        self.synchronize()
        elapsed = time.perf_counter() - started
        return {'boxes': boxes, 'pixel_box': pixel_box,
                'quality': candidate_quality(response.detach().float().cpu().numpy(), pixel_box, view),
                'forward_seconds': elapsed}

    def _map_prediction(self, result, view):
        # Preserve upstream tensor arithmetic at alpha=1 for exact baseline
        # and for SSFM's ordinary, non-seam bilinear searches.
        g = view.geometry
        if g.alpha == 1 and not view.periodic and view.method != 'bfov':
            cx, cy, w, h = (result['boxes'].mean(dim=0) * self.params.search_size / g.rx).tolist()
            mapped = [cx + (g.cx - g.crop_h/2) - w/2, cy + (g.cy - g.crop_h/2) - h/2, w, h]
            return clip_box(mapped, g.height, g.width, margin=10)
        return view.map_box(result['pixel_box'])

    def track(self, image, info=None):
        self.frame_id += 1
        previous = list(self.state)
        lap = expansion(previous[1] + previous[3] / 2, image.shape[0], self.putrack.laps)
        geometry = search_geometry(previous, image.shape, self.params.search_factor,
                                   self.params.search_size, lap['alpha'])
        method = self.putrack.sasc.method if self.putrack.sasc.enabled else 'constant'
        first_method = 'constant' if method == 'dual_view' else method
        view = sample_search(image, geometry, first_method, self.putrack.sasc.bfov_projection)
        views = [view]
        candidates = [self._forward_search(view)]
        selected, reason, extra_seconds = 0, 'single_view', 0.
        if method == 'dual_view' and geometry.crosses_seam:
            started = time.perf_counter()
            second = sample_search(image, geometry, 'periodic_bilinear')
            # A valid second view must contain real restored pixels. Skip if
            # vertical padding leaves no valid image rows or the crops coincide.
            if (~second.mask).any() and not np.array_equal(second.patch, view.patch):
                views.append(second)
                candidates.append(self._forward_search(second))
                selected, reason = select_candidate(candidates[0], candidates[1], self.putrack.sasc)
            else:
                reason = 'no_distinct_valid_second_view'
            extra_seconds = time.perf_counter() - started
        result, view = candidates[selected], views[selected]
        self.state = self._map_prediction(result, view)
        self.last_views = None
        if self.capture_views:
            self.last_views = {'search': view.patch.copy(), 'template': self.z_patch_arr.copy()}
            if len(views) == 2:
                self.last_views.update(original=views[0].patch.copy(), periodic=views[1].patch.copy())
            elif view.periodic:
                self.last_views['padding_reference'] = sample_search(image, geometry, 'constant').patch
        self.last_diagnostic = {
            'frame': self.frame_id, 'previous_bbox': previous, 'geometry': geometry.to_dict(),
            'laps': lap, 'method': method, 'periodic_sampling': view.periodic,
            'seam_risk': geometry.crosses_seam, 'forward_calls': len(candidates),
            'selected_view': selected, 'selection_reason': reason,
            'candidates': [{'method': v.method, **r['quality'], 'forward_seconds': r['forward_seconds']}
                           for v, r in zip(views, candidates)],
            'extra_view_seconds': extra_seconds, 'final_prediction': list(self.state),
        }
        if view.bfov_context:
            self.last_diagnostic['bfov'] = view.bfov_context[3]
        output = {'target_bbox': self.state}
        if self.save_all_boxes:
            output['all_boxes'] = [v for b in (result['boxes'] * self.params.search_size).tolist()
                                   for v in view.map_box(b)]
        return output


def get_tracker_class():
    return PUTrack
