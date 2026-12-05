"""Single-target bridge to DTPTrack's unchanged evaluation pipeline."""
from pathlib import Path
from types import SimpleNamespace
import sys
import numpy as np
import torch


class DTPTracker:
    def __init__(self,root,checkpoint):
        self.root=root;repo=root/'models/01_visual/DTPTrack';sys.path.insert(0,str(repo))
        from trackit.core.runtime.utils.custom_yaml_loader import load_yaml
        from trackit.models import ModelImplementationSuggestions
        from trackit.models.methods.DTPTrack.builder import build_LoRAT_model
        from trackit.runners.evaluation.distributed.tracker_evaluator.default.pipelines.DTPTrack.builder import build_DTPTrack_pipeline
        from safetensors.torch import load_file
        self.config=load_yaml(str(repo/'config/DTPTrack/Base/config.yaml'),{'num_io_threads_per_worker':1,'num_train_workers':1,'num_val_workers':1,'num_eval_workers':1})
        self.config['model']['backbone']['parameters']['pretrained_cfg_overlay']={'file':str(root/'checkpoints/DTPTrack/pretrained/dinov2_vitb14_pretrain.pth')}
        self.model=build_LoRAT_model(self.config,ModelImplementationSuggestions(device=torch.device('cuda'),load_pretrained=True,optimize_for_inference=True))
        state=load_file(str(checkpoint));missing,unexpected=self.model.load_state_dict(state,strict=False)
        trainable={name for name,p in self.model.named_parameters() if p.requires_grad}
        assert not unexpected and not (set(missing)&trainable),(missing,unexpected)
        self.model.eval()
        from trackit.models.compiling.plain.auto_mixed_precision_option import AutoMixedPrecisionOption
        self.amp = AutoMixedPrecisionOption.from_config(self.config['run']['runner']['test']['inference_engine']['auto_mixed_precision'])
        self.pipeline=build_DTPTrack_pipeline(self.config['run']['runner']['test']['evaluator']['pipeline'],self.config,torch.device('cuda'))
    def forward(self,inputs):
        with torch.autocast('cuda', enabled=self.amp.enabled, dtype=self.amp.dtype):
            return self.model(**inputs)
    def initialize(self,image,task):
        from trackit.runners.evaluation.distributed.tracker_evaluator import EvaluatorContext
        from trackit.runners.evaluation.distributed.tracker_evaluator.default.types import TrackerEvaluationPipeline_Context
        from trackit.data.protocol.eval_input import TrackerEvalData,TrackerEvalData_TaskDesc,TrackerEvalData_FrameData
        from trackit.core.utils.siamfc_cropping import get_siamfc_cropping_params,apply_siamfc_cropping
        from trackit.core.transforms.dataset_norm_stats import get_dataset_norm_stats_transform
        from pano_track.native_protocol import annotation_box
        self.frame=0;global_objects={};self.context=TrackerEvaluationPipeline_Context({},global_objects)
        self.pipeline.start(EvaluatorContext(0,1,1,torch.float32,self.amp.dtype if self.amp.enabled else None,self.model),global_objects)
        x,y,w,h=annotation_box(task.init_bbox,task.width,task.height);bbox=np.array([x,y,x+w,y+h])
        raw=torch.from_numpy(image).permute(2,0,1).cuda().float();size=np.array(self.config['common']['template_size'])
        params=get_siamfc_cropping_params(bbox,2.,size)
        z,avg,params=apply_siamfc_cropping(raw,size,params,'bilinear',False)
        z.div_(255.);get_dataset_norm_stats_transform('imagenet',inplace=True)(z)
        frame=TrackerEvalData_FrameData(0,bbox,None,{'curated_image':z.cpu().numpy(),'image_mean':avg,'curation_parameter':params})
        data=TrackerEvalData([TrackerEvalData_TaskDesc(0,SimpleNamespace(),frame,None,False)],{})
        self.pipeline.initialize(data,self.forward,self.context,self.model)
    def track(self,image):
        from trackit.data.protocol.eval_input import TrackerEvalData,TrackerEvalData_TaskDesc,TrackerEvalData_FrameData
        from trackit.runners.evaluation.distributed.tracker_evaluator.default.types import TrackingPipeline_ResultHolder
        self.frame+=1;self.context.temporary_objects.clear()
        frame=TrackerEvalData_FrameData(self.frame,None,None,{'image':torch.from_numpy(image).permute(2,0,1).cuda()})
        data=TrackerEvalData([TrackerEvalData_TaskDesc(0,None,None,frame,False)],{});result=TrackingPipeline_ResultHolder([0])
        self.pipeline.track(data,self.forward,self.context,result,self.model)
        b=result.get(0).box
        return {'target_bbox':[float(b[0]),float(b[1]),float(b[2]-b[0]),float(b[3]-b[1])]}
