"""Short real-checkpoint validation of all presets and predecessor parity; not a benchmark."""
import argparse
import importlib.util
import json
from pathlib import Path
import sys
import numpy as np
from .factory import ROOT, REPO, build_tracker
from .ablations import presets
from .sasc import search_geometry
from .io import write_json
sys.path.insert(0,str(ROOT))


def main():
    import cv2
    import torch
    from pano_track.training import final_tasks
    from pano_track.experiment import build_inference_task
    from pano_track.adapters.base import _read_rgb
    from .run_benchmark import save_views
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--frames',type=int,default=8)
    args=p.parse_args()
    if args.frames <= 0:
        p.error('--frames must be positive')
    if args.output.exists() and any(args.output.iterdir()):
        raise ValueError('Use an empty validation output directory')
    torch.set_num_threads(1);cv2.setNumThreads(1)
    tasks=final_tasks(ROOT/'data/final_V2','val',check_files=False)
    selected={}
    for task in tasks:
        if len(task.frames)<=task.init_frame:continue
        prompt=build_inference_task(task,'vision')
        g=search_geometry(prompt.init_bbox,(task.height,task.width,3),4,256)
        key='seam' if g.crosses_seam else 'interior'
        selected.setdefault(key,prompt)
        if len(selected)==2:break
    if len(selected)!=2:raise ValueError('Need both interior and seam-risk validation prompts')
    clips={name:[_read_rgb(path) for path in t.frames[t.init_frame-1:t.init_frame+args.frames]]
           for name,t in selected.items()}
    tracker=build_tracker()
    rows={}; saved_predictions={};templates={}
    for name,config in presets().items():
        tracker.putrack=config
        forwards=0;seam_frames=0;second=0;chosen=0;cost=0.
        saved_predictions[name]={}
        for label,prompt in selected.items():
            images=clips[label]
            tracker.initialize(images[0],{'init_bbox':list(prompt.init_bbox)})
            if label not in templates:templates[label]=tracker.z_patch_arr.copy()
            np.testing.assert_array_equal(templates[label],tracker.z_patch_arr)
            values=[]
            for i,image in enumerate(images[1:],1):
                tracker.capture_views=(label=='seam' and i==1)
                values.append(tracker.track(image)['target_bbox'])
                d=tracker.last_diagnostic
                expected_two=config.sasc.enabled and config.sasc.method=='dual_view' and d['seam_risk']
                if not expected_two:assert d['forward_calls']==1,(name,d)
                assert 1<=d['forward_calls']<=2
                forwards+=d['forward_calls'];seam_frames+=d['seam_risk']
                second+=d['forward_calls']==2;chosen+=d['selected_view']==1;cost+=d['extra_view_seconds']
                box=values[-1]
                assert np.isfinite(box).all() and 0<=box[0]<prompt.width and 0<=box[1]<prompt.height
                assert 0<box[2]<=prompt.width and 0<box[3]<=prompt.height
                if tracker.capture_views:save_views(args.output/'views',name.replace('/','__'),image,tracker)
            saved_predictions[name][label]=values
        rows[name]={'tracking_frames':sum(len(c)-1 for c in clips.values()),'model_forwards':forwards,
                    'seam_risk_frames':seam_frames,'second_forward_frames':second,
                    'second_view_selected':chosen,'extra_view_seconds':cost}
        print(name,rows[name],flush=True)
    parity={}
    for legacy_name,enabled,preset_name in [('OSTrack_SSFM',False,'components/baseline'),
        ('OSTrack_SSFM',True,'components/sasc'),('OSTrack_LAPS',True,'components/laps')]:
        repo=REPO.with_name(legacy_name)
        sys.path.append(str(repo))
        spec=importlib.util.spec_from_file_location('legacy_'+legacy_name,repo/'lib/test/tracker/ostrack.py')
        module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
        legacy=module.OSTrack.__new__(module.OSTrack)
        legacy.__dict__.update(tracker.__dict__)
        legacy.debug=False;legacy.use_visdom=False;legacy.ssfm_enabled=enabled
        legacy.capture_ssfm_views=False
        delta=0.
        for label,prompt in selected.items():
            images=clips[label]
            legacy.initialize(images[0],{'init_bbox':list(prompt.init_bbox)})
            expected=saved_predictions[preset_name][label]
            for i,image in enumerate(images[1:]):
                box=legacy.track(image)['target_bbox']
                delta=max(delta,float(np.max(np.abs(np.array(box)-expected[i]))))
                np.testing.assert_allclose(box,expected[i],rtol=0,atol=1e-4,
                                           err_msg=f'{preset_name}/{label}/{i}')
        parity[preset_name]={'reference':legacy_name,'max_absolute_bbox_error':delta,'tolerance':1e-4}
    report={'partial':True,'purpose':'Implementation validation only; no full-dataset metric claim',
            'split':'val','tasks':{k:t.task_id for k,t in selected.items()},'rows':rows,
            'original_template_identical':True,'predecessor_parity':parity}
    write_json(args.output/'validation.json',report)
    write_json(args.output/'predictions.json',saved_predictions)
    print(json.dumps(report['predecessor_parity'],indent=2),flush=True)


if __name__=='__main__':main()
