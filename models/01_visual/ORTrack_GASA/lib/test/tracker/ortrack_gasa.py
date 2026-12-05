"""ORTrack with LAPS and periodic-bilinear SASC in its search branch."""
import torch
from .ortrack import ORTrack
from gasa.mixin import GASASearchMixin
from gasa.settings import GASAConfig


class ORTrackGASA(GASASearchMixin, ORTrack):
    def __init__(self, params, dataset_name='PanoUAV'):
        super().__init__(params, dataset_name)
        self.setup_gasa(getattr(params, 'gasa', GASAConfig()))

    def track(self, image, info=None):
        self.frame_id += 1
        view, lap = self.gasa_view(image)
        search = self.preprocessor.process(view.patch, view.mask)
        with torch.no_grad():
            out_dict = self.network.forward(template=self.z_dict1.tensors,
                                             search=search.tensors, is_distill=self.is_distill)
        response = self.output_window * out_dict['score_map']
        pred_boxes = self.network.box_head.cal_bbox(response, out_dict['size_map'], out_dict['offset_map']).view(-1, 4)
        self.gasa_finish(image, view, lap, pred_boxes)
        if self.save_all_boxes:
            boxes = [v for b in (pred_boxes * self.params.search_size).tolist() for v in view.map_box(b)]
            return {'target_bbox': self.state, 'all_boxes': boxes}
        return {'target_bbox': self.state}


def get_tracker_class():
    return ORTrackGASA
