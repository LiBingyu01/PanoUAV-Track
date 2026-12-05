"""LAPS/SASC search adapter; native networks and template samplers are retained."""
import time
from .settings import GASAConfig
from .laps import expansion
from .sasc import search_geometry, sample_search


class GASASearchMixin:
    def synchronize(self):
        import torch
        torch.cuda.synchronize(next(self.network.parameters()).device)

    def setup_gasa(self, config=None):
        self.gasa = config if isinstance(config, GASAConfig) else GASAConfig.from_dict(config or {})
        if self.gasa.sasc.enabled and self.gasa.sasc.method == 'dual_view':
            raise ValueError('Dual-view candidate state management is not implemented for this adapter')
        self.capture_views = False
        self.last_views = None
        self.last_diagnostic = {}

    def initialize(self, image, info):
        if hasattr(self.network, 'track_query'):
            self.network.track_query = None
        if hasattr(self, 'h_state'):
            self.h_state = [None] * self.cfg.MODEL.NECK.N_LAYERS
        self.memory_ious = []
        self.last_views, self.last_diagnostic = None, {}
        return super().initialize(image, {**info, 'init_bbox': list(info['init_bbox'])})

    def gasa_view(self, image):
        previous = list(self.state)
        lap = expansion(previous[1] + previous[3] / 2, image.shape[0], self.gasa.laps)
        geometry = search_geometry(previous, image.shape, self.params.search_factor,
                                   self.params.search_size, lap['alpha'])
        method = self.gasa.sasc.method if self.gasa.sasc.enabled else 'constant'
        view = sample_search(image, geometry, method, self.gasa.sasc.bfov_projection)
        self._gasa_previous = previous
        self.synchronize()
        self._gasa_started = time.perf_counter()
        return view, lap

    def gasa_finish(self, image, view, lap, pred_boxes):
        self.synchronize()
        elapsed = time.perf_counter() - self._gasa_started
        pixel_box = (pred_boxes.mean(dim=0) * self.params.search_size).tolist()
        g = view.geometry
        if g.alpha == 1 and not view.periodic and view.method != 'bfov':
            # Retain native float32 scaling and continuous inverse for disabled-module parity.
            from lib.utils.box_ops import clip_box
            box = (pred_boxes.mean(dim=0) * self.params.search_size / g.rx).tolist()
            self.state = clip_box(self.map_box_back(box, g.rx), g.height, g.width, margin=10)
        else:
            self.state = view.map_box(pixel_box)
        self.last_views = {'search': view.patch.copy()} if self.capture_views else None
        if self.capture_views and hasattr(self, 'z_patch_arr'):
            self.last_views['template'] = self.z_patch_arr.copy()
        self.last_diagnostic = {'previous_bbox': self._gasa_previous,
            'geometry': g.to_dict(), 'laps': lap, 'method': view.method,
            'periodic_sampling': view.periodic, 'seam_risk': g.crosses_seam,
            'forward_calls': 1, 'selected_view': 0, 'selection_reason': 'single_view',
            'candidates': [{'method': view.method, 'forward_seconds': elapsed}],
            'extra_view_seconds': 0.0, 'final_prediction': list(self.state)}

    def memory_box(self, width):
        # Native planar template crops, with the periodic center represented inside the image.
        x, y, w, h = self.state
        return [((x + w / 2) % width) - w / 2, y, w, h]
