#!/usr/bin/env python3
"""Measure single-target tracker speed from decoded RGB input to CPU boxes."""
import argparse
from dataclasses import replace
import hashlib
import importlib
import json
import os
from pathlib import Path
import statistics
import sys
import time
from datetime import datetime, timezone

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.dont_write_bytecode = True


def read(path):
    return json.loads(Path(path).read_text())


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        while block := f.read(8 * 1024 * 1024): h.update(block)
    return h.hexdigest()


def synchronize():
    import torch
    torch.cuda.synchronize()


def parameter_dtypes(tracker):
    """Record actual parameter storage precision, outside all timed regions."""
    import torch
    seen_objects, seen_parameters, counts = set(), set(), {}
    def visit(obj, depth=0):
        if id(obj) in seen_objects or depth > 5:
            return
        seen_objects.add(id(obj))
        if isinstance(obj, torch.nn.Module):
            for parameter in obj.parameters():
                if id(parameter) not in seen_parameters:
                    seen_parameters.add(id(parameter))
                    dtype = str(parameter.dtype)
                    counts[dtype] = counts.get(dtype, 0) + parameter.numel()
        else:
            for name in ('tracker','native','network','model','predictor'):
                child = getattr(obj, name, None)
                if child is not None:
                    visit(child, depth+1)
    visit(tracker)
    return counts


def make_tracker(entry, config, checkpoint):
    from pano_track.adapters.base import AdapterContext
    from pano_track.model_interfaces import get_model_spec, FrameTrackerSession, PromptMode
    model = entry['model']
    if model == 'DTPTrack':
        from fps.dtp import DTPTracker
        return DTPTracker(ROOT, checkpoint), 'frame'
    if entry['kind'] == 'gasa':
        package = entry.get('package', 'gasa')
        group = '03_vision_language' if model == 'DUTrack_GASA' else '01_visual'
        repo = ROOT / 'models' / group / model
        sys.path.insert(0, str(repo))
        factory = importlib.import_module(package + '.factory')
        settings = importlib.import_module(package + '.settings')
        cls = getattr(settings, 'GASAConfig', None) or getattr(settings, 'PUTrackConfig')
        tracker = factory.build_tracker(cls.from_dict(config[package]), checkpoint, config['variant'], 'cuda')
        tracker.capture_views = False
        return tracker, 'gasa'
    spec = get_model_spec(model)
    context = AdapterContext(model=model, mode=entry.get('mode', 'vision'), root=ROOT,
        repo=spec.repo_path, checkpoints=ROOT/'checkpoints'/model,
        checkpoint_manifest={}, default_variant=config['variant'],
        config={**config, 'checkpoint':str(checkpoint)})
    module, symbol = config['factory'].split(':')
    tracker = getattr(importlib.import_module(module), symbol)(context)
    if model.startswith('SAM'):
        return tracker, 'foundation'
    return FrameTrackerSession(spec, tracker, PromptMode(context.mode)), 'frame'


def frame_trial(tracker, kind, task, images):
    from pano_track.adapters.base import _prediction_or_none
    from pano_track.geometry import split_circular_bbox
    synchronize(); start = time.perf_counter()
    if kind == 'gasa':
        tracker.initialize(images[0], {'init_bbox':list(task.init_bbox), 'class':task.category})
    else:
        tracker.initialize(images[0], task)
    synchronize(); initialization = time.perf_counter() - start
    timings, missing, boxes = [], 0, []
    for image in images[1:]:
        synchronize(); start = time.perf_counter()
        output = tracker.track(image)
        if kind == 'gasa':
            bbox = tuple(float(x) for x in output['target_bbox'])
            parts = split_circular_bbox(bbox, task.width, task.height)
        else:
            pred = _prediction_or_none(output, task.width, task.height)
            bbox = pred.bbox if pred is not None else None
        synchronize(); timings.append(time.perf_counter() - start)
        if bbox is None: missing += 1
        else: boxes.append(bbox)
    return {'frame_seconds':timings, 'seconds':sum(timings), 'frames':len(timings),
            'initialization_seconds':initialization, 'missing_predictions':missing,
            'prediction_sha256':hashlib.sha256(json.dumps(boxes).encode()).hexdigest()}


def worker(args):
    code_hashes = {str(p.relative_to(ROOT)):sha(p) for p in [Path(__file__),*Path(__file__).with_name('fps').glob('*.py')]}
    started = datetime.now(timezone.utc).isoformat()
    import gc
    import random
    import numpy as np
    import torch
    import cv2
    from PIL import Image
    from pano_track.benchmark import _load_sequence_tasks
    from pano_track.experiment import build_inference_task
    torch.set_num_threads(1); torch.set_num_interop_threads(1); cv2.setNumThreads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.manual_seed(0); np.random.seed(0); random.seed(0)
    plan = read(args.plan)
    entry = next(e for e in plan['experiments'] if e['id'] == args.experiment)
    config = read(ROOT/entry['summary'])['inference_config']
    checkpoint = args.checkpoint or ROOT/entry['checkpoint']
    if not checkpoint.is_file() and not args.checkpoint:
        checkpoint = Path(entry['resolved_checkpoint'])
    assert checkpoint.is_file(), checkpoint
    tasks, all_images = [], []
    for row in plan['tasks']:
        data_root = args.data_root or ROOT/'data/final_V2'
        task = next(t for t in _load_sequence_tasks(data_root, 'test', row['domain'], row['sequence'], False) if t.task_id == row['task_id'])
        assert task.init_frame == 1 and task.width == row['width'] and task.height == row['height']
        task = replace(task, frames=task.frames[:plan['tracking_frames']+1], ground_truth=task.ground_truth[:plan['tracking_frames']+1])
        images=[]
        for file in task.frames:
            with Image.open(file) as image:images.append(np.array(image.convert('RGB')))
        tasks.append(task);all_images.append(images)
    # Weight loading, raw RGB decoding and task selection are outside timing.
    warm_task=replace(tasks[0], frames=tasks[0].frames[:plan['warmup_frames']+1], ground_truth=tasks[0].ground_truth[:plan['warmup_frames']+1])
    records=[]
    with torch.inference_mode():
        for repetition in range(-1, plan['repetitions']):
            selected=[(warm_task,all_images[0][:plan['warmup_frames']+1])] if repetition<0 else list(zip(tasks,all_images))
            for task,images in selected:
                random.seed(0); np.random.seed(0); torch.manual_seed(0)
                tracker,kind=make_tracker(entry,config,checkpoint)
                if repetition < 0:
                    actual_parameter_dtypes = parameter_dtypes(tracker)
                # Some upstream constructors enable TF32 globally. Reapply the
                # common setting after construction, before any measured call.
                torch.backends.cuda.matmul.allow_tf32 = False
                torch.backends.cudnn.allow_tf32 = False
                torch.backends.cudnn.benchmark = False
                if kind=='foundation':
                    from fps.foundation import foundation_trial
                    result=foundation_trial(tracker,entry['model'],task,images)
                else:result=frame_trial(tracker,kind,task,images)
                del tracker
                gc.collect()
                if repetition>=0:
                    result.update(task_id=task.task_id,repetition=repetition)
                    records.append(result)
                    print(entry['id'],repetition,task.task_id,'FPS',result['frames']/result['seconds'],flush=True)
    total_frames=sum(r['frames'] for r in records);total_seconds=sum(r['seconds'] for r in records)
    repeats=[sum(r['frames'] for r in records if r['repetition']==i)/sum(r['seconds'] for r in records if r['repetition']==i) for i in range(plan['repetitions'])]
    import importlib.metadata
    versions={}
    for name in ['torch','torchvision','numpy','opencv-python','timm','transformers','tokenizers',
                 'mamba-ssm','causal-conv1d','pytorch-pretrained-bert','clip','hydra-core',
                 'safetensors','Pillow','triton','shapely']:
        try:versions[name]=importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:pass
    result={'id':entry['id'],'model':entry['model'],'status':'completed','FPS':total_frames/total_seconds,
        'latency_ms':1000*total_seconds/total_frames,'repeat_fps':repeats,'repeat_fps_std':statistics.stdev(repeats) if len(repeats)>1 else 0,
        'tracking_frames':total_frames,'tracking_seconds':total_seconds,'checkpoint':str(checkpoint),
        'checkpoint_sha256':sha(checkpoint),'plan_sha256':sha(args.plan),
        'mode':entry.get('mode','vl' if entry['model']=='DUTrack_GASA' else 'vision'),
        'started_at_utc':started,'completed_at_utc':datetime.now(timezone.utc).isoformat(),
        'inference_config':config,'records':records,'environment':{'python':sys.version,'executable':sys.executable,
        'versions':versions,'pythonpath':os.environ.get('PYTHONPATH',''),
        'cuda':torch.version.cuda,'device':torch.cuda.get_device_name(0),
        'torch_threads':torch.get_num_threads(),'tf32':torch.backends.cuda.matmul.allow_tf32,
        'cudnn_tf32':torch.backends.cudnn.allow_tf32,'cudnn_benchmark':torch.backends.cudnn.benchmark,
        'cpu_affinity':sorted(os.sched_getaffinity(0)),
        'precision':{'DTPTrack':'native FP16 autocast','SAM3.1':'native BF16 autocast; FP16 decoded input',
                     'MVLM':'FP32 tracker; native FP16 CLIP','UETrack':'FP32 tracker; native FP16 CLIP'}.get(entry['model'],'FP32'),
        'parameter_numel_by_dtype':actual_parameter_dtypes,
        'compile':False}, 'code_sha256':code_hashes}
    if entry['model']=='DTPTrack':
        backbone=ROOT/'checkpoints/DTPTrack/pretrained/dinov2_vitb14_pretrain.pth'
        result['backbone_checkpoint']={'path':str(backbone),'sha256':sha(backbone)}
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(result,indent=2)+'\n')
    print('COMPLETED',entry['id'],result['FPS'],flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--plan',required=True,type=Path);p.add_argument('--experiment',required=True)
    p.add_argument('--output',required=True,type=Path)
    p.add_argument('--data-root',type=Path,help='Defaults to data/final_V2 under this repository.')
    p.add_argument('--checkpoint',type=Path,help='Override the indexed checkpoint location, e.g. for LETrack.')
    worker(p.parse_args())
