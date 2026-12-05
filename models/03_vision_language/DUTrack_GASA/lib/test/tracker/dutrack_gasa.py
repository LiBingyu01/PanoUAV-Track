"""DUTrack with the LAPS/SASC search geometry from OSTrack_GASA.

The native language generation, temporal queries and memory selection remain
active. Initial and memory templates use native constant padding.
"""
import time
import numpy as np
import torch

from lib.models.dutrack import build_dutrack
from lib.models.dutrack.i2d import descriptgenRefiner
from lib.test.tracker.basetracker import BaseTracker
from lib.test.tracker.dutrack import DUTrack
from lib.test.tracker.data_utils import Preprocessor
from lib.test.utils.hann import hann2d
from lib.train.data.processing_utils import sample_target
from lib.utils.box_ops import clip_box
from lib.utils.ce_utils import generate_mask_cond
from gasa.settings import GASAConfig
from gasa.laps import expansion
from gasa.sasc import search_geometry, sample_search, candidate_quality, select_candidate


class DUTrackGASA(DUTrack):
    def __init__(self, params):
        BaseTracker.__init__(self, params)
        self.cfg = params.cfg
        raw = getattr(params, 'gasa', GASAConfig())
        self.gasa = raw if isinstance(raw, GASAConfig) else GASAConfig.from_dict(raw)
        self.device = torch.device(params.device)
        if self.device.type != 'cuda':
            raise ValueError('Native DUTrack requires CUDA')
        self.network = build_dutrack(params.cfg, training=False)
        checkpoint = torch.load(params.checkpoint, map_location='cpu', weights_only=False)
        state = checkpoint['net']
        loaded = self.network.load_state_dict(state, strict=True)
        self.checkpoint_load = {'strict': True, 'keys': len(state),
                               'epoch': checkpoint.get('epoch'),
                               'missing_keys': list(loaded.missing_keys),
                               'unexpected_keys': list(loaded.unexpected_keys)}
        del checkpoint, state
        self.network = self.network.to(self.device).eval()
        self.preprocessor = Preprocessor()
        self.feat_sz = self.cfg.TEST.SEARCH_SIZE // self.cfg.MODEL.BACKBONE.STRIDE
        self.output_window = hann2d(torch.tensor([self.feat_sz, self.feat_sz]).long(), centered=True).to(self.device)
        self.descriptgenRefiner = descriptgenRefiner(
            self.cfg.MODEL.BACKBONE.BLIP_DIR, self.cfg.MODEL.BACKBONE.BERT_DIR).eval()
        self.debug = 0
        self.save_all_boxes = getattr(params, 'save_all_boxes', False)
        self.capture_views = False
        self.state = None
        self.frame_id = 0
        self.last_views = None
        self.last_diagnostic = {}

    def initialize(self, image, info):
        # A worker reuses model weights, but every target starts a new history.
        self.network.track_query = None
        self.category = info.get('class')
        self.memory_ious = []
        self.last_diagnostic, self.last_views = {}, None
        with torch.no_grad():
            return super().initialize(image, {**info, 'class': self.category})

    def synchronize(self):
        if self.device.type == 'cuda':
            torch.cuda.synchronize(self.device)

    def _forward_search(self, view):
        self.synchronize()
        started = time.perf_counter()
        search = self.preprocessor.process(view.patch, view.mask)
        # Each candidate sees the same previous query. Only the winner commits.
        self.network.track_query = self._previous_query
        with torch.no_grad():
            output = self.network.forward(template=self._template_list,
                                          search=[search.tensors], descript=[[self.descript]])
            if isinstance(output, list):
                output = output[-1]
            response = self.output_window * output['score_map']
            boxes = self.network.box_head.cal_bbox(response, output['size_map'], output['offset_map']).view(-1, 4)
            pixel_box = (boxes.mean(dim=0) * self.params.search_size).tolist()
        self.synchronize()
        elapsed = time.perf_counter() - started
        return {'boxes': boxes, 'pixel_box': pixel_box,
                'quality': candidate_quality(response.detach().float().cpu().numpy(), pixel_box, view),
                'forward_seconds': elapsed, 'track_query': self.network.track_query,
                'pred_iou': output.get('pred_iou')}

    def _map_prediction(self, result, view):
        g = view.geometry
        if g.alpha == 1 and not view.periodic and view.method != 'bfov':
            cx, cy, w, h = (result['boxes'].mean(dim=0) * self.params.search_size / g.rx).tolist()
            mapped = [cx + (g.cx - g.crop_h/2) - w/2, cy + (g.cy - g.crop_h/2) - h/2, w, h]
            return clip_box(mapped, g.height, g.width, margin=10)
        return view.map_box(result['pixel_box'])

    def _update_memory(self, image, result):
        # Keep the original template sampler. Normalize a circular center so
        # a seam-crossing prediction cannot place its template beyond the ERP.
        box = list(self.state)
        box[0] = (box[0] + box[2]/2) % image.shape[1] - box[2]/2
        patch, scale, mask = sample_target(image, box, self.params.template_factor,
                                          output_sz=self.params.template_size)
        frame = self.preprocessor.process(patch, mask).tensors
        if self.frame_id > self.cfg.TEST.MEMORY_THRESHOLD:
            frame = frame.detach().cpu()
        self.memory_frames.append(frame)
        if self.cfg.MODEL.BACKBONE.CE_LOC:
            bbox = self.transform_bbox_to_crop(box, scale, frame.device).squeeze(1)
            self.memory_masks.append(generate_mask_cond(self.cfg, 1, frame.device, bbox))
        if result['pred_iou'] is not None:
            self.memory_ious.append(result['pred_iou'].squeeze(-1))

    def track(self, image, info=None):
        self.frame_id += 1
        previous = list(self.state)
        lap = expansion(previous[1] + previous[3]/2, image.shape[0], self.gasa.laps)
        geometry = search_geometry(previous, image.shape, self.params.search_factor,
                                   self.params.search_size, lap['alpha'])
        method = self.gasa.sasc.method if self.gasa.sasc.enabled else 'constant'
        first_method = 'constant' if method == 'dual_view' else method
        view = sample_search(image, geometry, first_method, self.gasa.sasc.bfov_projection)

        language_start = time.perf_counter()
        if self.updata_key:
            with torch.no_grad():
                self.descript = self.descriptgenRefiner(image, cls=self.category)
            self.his_state = list(self.state)
        language_seconds = time.perf_counter() - language_start
        if self.frame_id <= self.cfg.TEST.TEMPLATE_NUMBER:
            self._template_list = self.memory_frames.copy()
        else:
            self._template_list, _ = self.select_memory_frames()
        self._previous_query = self.network.track_query

        views = [view]
        candidates = [self._forward_search(view)]
        selected, reason, extra_seconds = 0, 'single_view', 0.
        if method == 'dual_view' and geometry.crosses_seam:
            started = time.perf_counter()
            second = sample_search(image, geometry, 'periodic_bilinear')
            if (~second.mask).any() and not np.array_equal(second.patch, view.patch):
                views.append(second)
                candidates.append(self._forward_search(second))
                selected, reason = select_candidate(candidates[0], candidates[1], self.gasa.sasc)
            else:
                reason = 'no_distinct_valid_second_view'
            extra_seconds = time.perf_counter() - started
        result, view = candidates[selected], views[selected]
        self.network.track_query = result['track_query']
        self.state = self._map_prediction(result, view)
        self.updata_key = self.ifupdata(self.his_state, self.state, *image.shape[:2])
        self._update_memory(image, result)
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
            'extra_view_seconds': extra_seconds, 'language_seconds': language_seconds,
            'language_description': self.descript, 'category': self.category,
            'memory_frames': len(self.memory_frames), 'final_prediction': list(self.state),
        }
        if view.bfov_context:
            self.last_diagnostic['bfov'] = view.bfov_context[3]
        output = {'target_bbox': self.state}
        if self.save_all_boxes:
            output['all_boxes'] = [v for b in (result['boxes'] * self.params.search_size).tolist()
                                   for v in view.map_box(b)]
        return output


def get_tracker_class():
    return DUTrackGASA
