"""Native SAM timing bridges with decoded RGB inputs and native preprocessing."""
import hashlib
import json
import sys
import time
import uuid
import numpy as np
import torch
from PIL import Image


def sync():torch.cuda.synchronize()


def box(mask):
    if hasattr(mask,'detach'):mask=mask.detach().cpu().numpy()
    ys,xs=np.where(np.asarray(mask)>0)
    return None if not len(xs) else (float(xs.min()),float(ys.min()),float(xs.max()-xs.min()+1),float(ys.max()-ys.min()+1))


class DecodedFrames:
    """Resize/normalize on demand, charging preprocessing to the frame that uses it.

    Matches the upstream PIL resize and normalization, with a single-frame cache
    to avoid preprocessing the same frame once for every SAM2Long memory branch.
    Raw RGB decoding has already completed outside the measured region.
    """
    def __init__(self, images, size, mean, std, sam3=False):
        self.images,self.size,self.sam3=images,size,sam3
        self.mean=torch.tensor(mean,dtype=torch.float16 if sam3 else torch.float32)[:,None,None]
        self.std=torch.tensor(std,dtype=self.mean.dtype)[:,None,None]
        self.last_index=None;self.last=None
    def __len__(self):return len(self.images)
    @property
    def shape(self):return torch.Size((len(self.images),3,self.size,self.size))
    @property
    def device(self):return torch.device('cpu')
    def __getitem__(self,index):
        if isinstance(index,torch.Tensor):index=index.cpu().tolist()
        if isinstance(index,np.ndarray):index=index.tolist()
        if isinstance(index,slice):index=list(range(len(self.images)))[index]
        if isinstance(index,(list,tuple)):
            return torch.stack([self[i] for i in index])
        if index==self.last_index:return self.last
        if self.sam3:
            from torchvision.transforms import functional as TF
            tensor=TF.to_tensor(TF.resize(Image.fromarray(self.images[index]),(self.size,self.size))).to(self.mean.dtype)
        else:
            img=np.array(Image.fromarray(self.images[index]).resize((self.size,self.size)).convert('RGB'))/255.0
            tensor=torch.from_numpy(img).permute(2,0,1).to(self.mean.dtype)
        tensor.sub_(self.mean).div_(self.std)
        self.last_index,self.last=index,tensor
        return tensor


def foundation_trial(runner,name,task,images):
    from pano_track.adapters.sam_native import _prompt_box
    if name=='SAM3.1':return sam3_trial(runner,task,images)
    module=sys.modules['sam2.sam2_video_predictor']
    original=module.load_video_frames
    original_progress=module.tqdm
    module.tqdm=lambda iterable,*args,**kwargs:iterable
    module.load_video_frames=lambda **kw:(DecodedFrames(images,kw['image_size'],kw.get('img_mean',(0.485,0.456,0.406)),kw.get('img_std',(0.229,0.224,0.225))),task.height,task.width)
    predictor=runner.predictor
    try:
        sync();start=time.perf_counter()
        state=predictor.init_state(video_path='decoded-rgb',offload_video_to_cpu=True,offload_state_to_cpu=False)
        if 'num_pathway' not in state:state.update(num_pathway=3,iou_thre=.1,uncertainty=2.)
        _,ids,masks=predictor.add_new_points_or_box(inference_state=state,frame_idx=0,obj_id=1,box=_prompt_box(task))
        predictor.propagate_in_video_preflight(state)
        sync();initialization=time.perf_counter()-start
        boxes=[];timings=[]
        if name=='SAM2Long':
            # The native algorithm chooses memory paths over the complete sequence.
            # Preserve that behavior and count all propagation and output costs.
            sync();start=time.perf_counter()
            ids,masks=runner._propagate(state,0)
            j=list(ids).index(1)
            for m in masks[1:]:boxes.append(box(m[j,0]))
            sync();elapsed=time.perf_counter()-start
            assert len(boxes)==len(images)-1
        else:
            it=iter(predictor.propagate_in_video(state,start_frame_idx=0))
            first=next(it);assert first[0]==0
            for fid in range(1,len(images)):
                sync();start=time.perf_counter()
                idx,ids,masks=next(it);assert idx==fid
                pred=box(masks[list(ids).index(1),0]>0)
                sync();timings.append(time.perf_counter()-start);boxes.append(pred)
            elapsed=sum(timings)
        predictor.reset_state(state)
        return {'frames':len(boxes),'seconds':elapsed,'frame_seconds':timings,
                'initialization_seconds':initialization,'missing_predictions':sum(b is None for b in boxes),
                'prediction_sha256':hashlib.sha256(json.dumps(boxes).encode()).hexdigest(),
                'execution':'offline sequence throughput' if name=='SAM2Long' else 'sequential frame latency'}
    finally:
        module.load_video_frames=original
        module.tqdm=original_progress


def sam3_trial(runner,task,images):
    from pano_track.adapters.sam_native import _prompt_box
    from sam3.model import sam3_multiplex_tracking as module
    original=module.load_resource_as_video_frames
    original_progress=module.tqdm
    module.tqdm=lambda iterable,*args,**kwargs:iterable
    module.load_resource_as_video_frames=lambda **kw:(DecodedFrames(images,kw['image_size'],kw.get('img_mean',(.5,.5,.5)),kw.get('img_std',(.5,.5,.5)),sam3=True),task.height,task.width)
    predictor=runner.predictor;sid=str(uuid.uuid4())
    try:
        sync();start=time.perf_counter()
        state=predictor.model.init_state(resource_path='decoded-rgb.mp4',offload_video_to_cpu=True,async_loading_frames=False)
        predictor._all_inference_states[sid]={'state':state,'session_id':sid,'start_time':time.time(),'last_use_time':time.time()}
        x1,y1,x2,y2=_prompt_box(task)
        predictor.handle_request({'type':'add_prompt','session_id':sid,'frame_index':0,'obj_id':1,
            'points':[[float(x1/task.width),float(y1/task.height)],[float(x2/task.width),float(y2/task.height)]],
            'point_labels':[2,3],'rel_coordinates':True})
        predictor.model.add_action_history(state,'add',frame_idx=0,obj_ids=[1])
        propagation,object_ids=predictor.model.parse_action_history_for_propagation(state)
        assert propagation=='propagation_partial' and 1 in object_ids
        it=iter(predictor.handle_stream_request({'type':'propagate_in_video','session_id':sid,
            'propagation_direction':'forward','start_frame_index':0,'max_frame_num_to_track':len(images),
            'evict_cached_frame_outputs':True}))
        first=next(it);assert int(first['frame_index'])==0
        sync();initialization=time.perf_counter()-start
        boxes=[];timings=[]
        for fid in range(1,len(images)):
            sync();start=time.perf_counter()
            item=next(it);assert int(item['frame_index'])==fid
            masks=runner._masks(item.get('outputs',{}));pred=box(masks[1]) if 1 in masks else None
            sync();timings.append(time.perf_counter()-start);boxes.append(pred)
        return {'frames':len(boxes),'seconds':sum(timings),'frame_seconds':timings,
                'initialization_seconds':initialization,'missing_predictions':sum(b is None for b in boxes),
                'prediction_sha256':hashlib.sha256(json.dumps(boxes).encode()).hexdigest(),
                'execution':'native instance propagation; native SAM3 mixed precision'}
    finally:
        if sid in predictor._all_inference_states:predictor.handle_request({'type':'close_session','session_id':sid})
        module.load_resource_as_video_frames=original
        module.tqdm=original_progress
