"""ODTrack with LAPS and periodic-bilinear SASC in its search branch."""
import torch
from .odtrack import ODTrack
from . import odtrack as _native
from gasa.mixin import GASASearchMixin
from gasa.settings import GASAConfig


class ODTrackGASA(GASASearchMixin, ODTrack):
    def __init__(self, params):
        super().__init__(params)
        self.setup_gasa(getattr(params, 'gasa', GASAConfig()))

    def track(self, image, info=None):
        H, W, _ = image.shape
        self.frame_id += 1
        view, lap = self.gasa_view(image)
        search = self.preprocessor.process(view.patch, view.mask)
        box_mask_z = None
        if self.frame_id <= self.cfg.TEST.TEMPLATE_NUMBER:
            template_list = self.memory_frames.copy()
            if self.cfg.MODEL.BACKBONE.CE_LOC:
                box_mask_z = torch.cat(self.memory_masks, dim=1)
        else:
            template_list, box_mask_z = self.select_memory_frames()
        with torch.no_grad():
            out_dict = self.network.forward(template=template_list, search=[search.tensors],
                                             ce_template_mask=box_mask_z)
        if isinstance(out_dict, list):
            out_dict = out_dict[-1]
        response = self.output_window * out_dict['score_map']
        pred_boxes = self.network.box_head.cal_bbox(response, out_dict['size_map'], out_dict['offset_map']).view(-1, 4)
        self.gasa_finish(image, view, lap, pred_boxes)

        z_patch_arr, z_resize_factor, z_amask_arr = _native.sample_target(
            image, self.memory_box(image.shape[1]), self.params.template_factor, output_sz=self.params.template_size)
        cur_frame = self.preprocessor.process(z_patch_arr, z_amask_arr)
        frame = cur_frame.tensors
        if self.frame_id > self.cfg.TEST.MEMORY_THRESHOLD:
            frame = frame.detach().cpu()
        self.memory_frames.append(frame)
        if self.cfg.MODEL.BACKBONE.CE_LOC:
            template_bbox = self.transform_bbox_to_crop(self.memory_box(image.shape[1]), z_resize_factor, frame.device).squeeze(1)
            self.memory_masks.append(_native.generate_mask_cond(self.cfg, 1, frame.device, template_bbox))
        if 'pred_iou' in out_dict:
            self.memory_ious.append(out_dict['pred_iou'].squeeze(-1))
        if self.save_all_boxes:
            boxes = [v for b in (pred_boxes * self.params.search_size).tolist() for v in view.map_box(b)]
            return {'target_bbox': self.state, 'all_boxes': boxes}
        return {'target_bbox': self.state}


def get_tracker_class():
    return ODTrackGASA
