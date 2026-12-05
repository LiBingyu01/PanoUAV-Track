"""MCITrack with LAPS and periodic-bilinear SASC in its search branch."""
import torch
from .mcitrack import MCITRACK
from . import mcitrack as _native
from gasa.mixin import GASASearchMixin
from gasa.settings import GASAConfig


class MCITRACKGASA(GASASearchMixin, MCITRACK):
    def __init__(self, params, dataset_name='PanoUAV'):
        super().__init__(params, dataset_name)
        self.setup_gasa(getattr(params, 'gasa', GASAConfig()))

    def track(self, image, info=None):
        self.frame_id += 1
        view, lap = self.gasa_view(image)
        search = self.preprocessor.process(view.patch)
        with torch.no_grad():
            enc_opt = self.network.forward_encoder(self.template_list, [search], self.template_anno_list)
            encoder_out, out_neck, h = self.network.forward_neck(enc_opt, self.h_state.copy())
            out_dict = self.network.forward_decoder(feature=out_neck)
        response = out_dict['score_map']
        if self.cfg.TEST.WINDOW:
            response = self.output_window * response
        if 'size_map' in out_dict:
            pred_boxes, conf_score = self.network.decoder.cal_bbox(
                response, out_dict['size_map'], out_dict['offset_map'], return_score=True)
        else:
            pred_boxes, conf_score = self.network.decoder.cal_bbox(
                response, out_dict['offset_map'], return_score=True)
        pred_boxes = pred_boxes.view(-1, 4)
        self.gasa_finish(image, view, lap, pred_boxes)
        self.h_state = h
        if conf_score.item() < self.update_h_t:
            self.h_state = [None] * self.cfg.MODEL.NECK.N_LAYERS

        if self.num_template > 1 and conf_score > self.update_threshold:
            z_patch_arr, resize_factor = _native.sample_target(
                image, self.memory_box(image.shape[1]), self.params.template_factor, output_sz=self.params.template_size)
            template = self.preprocessor.process(z_patch_arr)
            self.memory_template_list.append(template)
            prev_box_crop = _native.transform_image_to_crop(
                torch.tensor(self.memory_box(image.shape[1])), torch.tensor(self.memory_box(image.shape[1])), resize_factor,
                torch.Tensor([self.params.template_size, self.params.template_size]), normalize=True)
            self.memory_template_anno_list.append(prev_box_crop.to(template.device).unsqueeze(0))
            if len(self.memory_template_list) > self.memory_bank:
                self.memory_template_list.pop(0)
                self.memory_template_anno_list.pop(0)
        if self.frame_id % self.update_intervals == 0:
            length = len(self.memory_template_anno_list)
            interval = length // self.num_template
            for i in range(1, self.num_template):
                idx = min(interval * i, length)
                self.template_list.append(self.memory_template_list[idx])
                self.template_list.pop(1)
                self.template_anno_list.append(self.memory_template_anno_list[idx])
                self.template_anno_list.pop(1)
        assert len(self.template_list) == self.num_template
        return {'target_bbox': self.state, 'best_score': conf_score}


def get_tracker_class():
    return MCITRACKGASA
