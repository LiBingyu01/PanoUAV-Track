"""Isolated val/test inference with independent module settings and circular output."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from .factory import REPO, ROOT, DEFAULT_CHECKPOINT, DEFAULT_VARIANT, build_tracker
from .settings import load_config, GASAConfig
from .io import sha256, write_json
sys.path.insert(0, str(ROOT))


def load_tasks(data_root, split, max_tasks=None, max_frames=None, task_ids=None):
    from pano_track.training import final_tasks
    tasks = final_tasks(Path(data_root), split, check_files=False,
                        max_tasks=max_tasks if not task_ids else None)
    if task_ids:
        tasks = tuple(t for t in tasks if t.task_id in task_ids)
        if {t.task_id for t in tasks} != set(task_ids):
            raise ValueError('Unknown --task-id')
        if max_tasks:
            tasks = tasks[:max_tasks]
    if max_frames:
        tasks = tuple(replace(t, frames=t.frames[:t.init_frame+max_frames],
                              ground_truth=t.ground_truth[:t.init_frame+max_frames]) for t in tasks)
    if not tasks:
        raise ValueError('No tasks selected')
    return tasks


def save_views(directory, name, image, tracker):
    import cv2
    from pano_track.geometry import split_circular_bbox
    directory = Path(directory)/name.replace('/', '__')
    directory.mkdir(parents=True, exist_ok=True)
    for key, view in tracker.last_views.items():
        cv2.imwrite(str(directory/f'{key}.png'), cv2.cvtColor(view, cv2.COLOR_RGB2BGR))
    overlay = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
    for x, y, w, h in split_circular_bbox(tracker.state, image.shape[1], image.shape[0]):
        cv2.rectangle(overlay, (round(x), round(y)), (round(x+w), round(y+h)), (0,255,0), 2)
    cv2.imwrite(str(directory/'panorama_prediction.png'), overlay)
    write_json(directory/'geometry.json', tracker.last_diagnostic)


def run_task(tracker, task, output, visual_budget=0):
    # task is a prompt-only InferenceTask: no future GT enters this function.
    from pano_track.adapters.base import _read_rgb
    from pano_track.geometry import split_circular_bbox
    def serialize(box):
        return {'bbox': list(box), 'segments': [list(s) for s in split_circular_bbox(box, task.width, task.height)]}
    predictions = [None] * len(task.frames)
    image = _read_rgb(task.frames[task.init_frame-1])
    tracker.synchronize()
    start = time.perf_counter()
    tracker.initialize(image, {'init_bbox': list(task.init_bbox)})
    tracker.synchronize()
    stats = {key: 0 for key in ('tracking_frames', 'model_forwards', 'seam_risk_frames',
                                'second_forward_frames', 'second_view_selected')}
    stats.update(initialization_seconds=time.perf_counter()-start, tracking_seconds=0.,
                 extra_view_seconds=0., forward_seconds=0.)
    predictions[task.init_frame-1] = serialize(task.init_bbox)
    events, saved = [], 0
    with ThreadPoolExecutor(max_workers=2) as pool:
        pending = {i: pool.submit(_read_rgb, task.frames[i])
                   for i in range(task.init_frame, min(task.init_frame+2, len(task.frames)))}
        for i in range(task.init_frame, len(task.frames)):
            image = pending.pop(i).result()
            if i+2 < len(task.frames):
                pending[i+2] = pool.submit(_read_rgb, task.frames[i+2])
            tracker.capture_views = saved < visual_budget
            tracker.synchronize()
            start = time.perf_counter()
            prediction = tracker.track(image)
            tracker.synchronize()
            stats['tracking_seconds'] += time.perf_counter()-start
            predictions[i] = serialize(prediction['target_bbox'])
            d = tracker.last_diagnostic
            stats['tracking_frames'] += 1
            stats['model_forwards'] += d['forward_calls']
            stats['seam_risk_frames'] += int(d['seam_risk'])
            stats['second_forward_frames'] += int(d['forward_calls'] == 2)
            stats['second_view_selected'] += int(d['selected_view'] == 1)
            stats['extra_view_seconds'] += d['extra_view_seconds']
            stats['forward_seconds'] += sum(v['forward_seconds'] for v in d['candidates'])
            if d['seam_risk'] or tracker.gasa.sasc.method == 'bfov':
                events.append({'sequence_frame': i+1, **d})
            if tracker.capture_views and (saved == 0 or d['seam_risk']):
                save_views(output/'visualizations', task.task_id+f'__{i+1:06d}', image, tracker)
                saved += 1
    write_json(output/'events'/f"{task.task_id.replace('/', '__')}.json", events)
    return predictions, stats


def worker(args):
    import cv2
    import torch
    from pano_track.experiment import build_inference_task
    from pano_track.adapters.base import _read_rgb
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    manifest = json.loads((args.output/'config.json').read_text())
    config = GASAConfig.from_dict(manifest['inference_config']['gasa'])
    tasks = load_tasks(manifest['data_root'], manifest['split'], **manifest['selection'])
    tracker = build_tracker(config, manifest['inference_config']['checkpoint'],
                            manifest['inference_config']['variant'], args.device)
    selected = tasks[args.worker::manifest['shards']]
    predictions, stats = {}, {}
    import timm
    runtime = {'timm': timm.__version__, 'numpy': __import__('numpy').__version__, 'checkpoint_load': 'strict=True', 'python': sys.version.split()[0], 'torch': torch.__version__,
               'cuda': torch.version.cuda, 'opencv': cv2.__version__,
               'device': torch.cuda.get_device_name() if args.device == 'cuda' else 'cpu',
               'threads': torch.get_num_threads()}
    # Warmup on the first prompt image; reset before measuring each task.
    if selected:
        prompt = build_inference_task(selected[0], 'vision')
        image = _read_rgb(prompt.frames[prompt.init_frame-1])
        tracker.initialize(image, {'init_bbox': list(prompt.init_bbox)})
        for _ in range(2):
            tracker.track(image)
    for n, task in enumerate(selected, 1):
        values, diagnostic = run_task(tracker, build_inference_task(task, 'vision'), args.output,
                                      manifest['visualize'] if n == 1 else 0)
        predictions[task.task_id], stats[task.task_id] = values, diagnostic
        write_json(args.output/'shards'/f'{args.worker}.json', {'predictions': predictions, 'stats': stats, 'runtime': runtime})
        print(f'worker={args.worker} targets={n}/{len(selected)} forwards={diagnostic["model_forwards"]}', flush=True)
    if not selected:
        write_json(args.output/'shards'/f'{args.worker}.json', {'predictions': {}, 'stats': {}, 'runtime': runtime})


def main():
    from pano_track.training import dataset_signature
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--config', type=Path)
    p.add_argument('--set', action='append', default=[], metavar='GROUP.KEY=VALUE')
    p.add_argument('--data-root', type=Path, default=ROOT/'data/final_V2')
    p.add_argument('--split', choices=('val', 'test'), default='val')
    p.add_argument('--checkpoint', type=Path, default=DEFAULT_CHECKPOINT)
    p.add_argument('--variant', default=DEFAULT_VARIANT)
    p.add_argument('--gpus', default='0')
    p.add_argument('--device', choices=('cuda', 'cpu'), default='cuda')
    p.add_argument('--max-tasks', type=int)
    p.add_argument('--max-frames', type=int, help='Tracking frames per target; marks results partial')
    p.add_argument('--task-id', action='append', dest='task_ids')
    p.add_argument('--visualize', type=int, default=0, help='Debug views per worker; FPS includes capture overhead')
    p.add_argument('--worker', type=int, help=argparse.SUPPRESS)
    args = p.parse_args()
    args.output = args.output.resolve()
    if args.worker is not None:
        worker(args)
        return
    config = load_config(args.config, args.set)
    if any(v is not None and v <= 0 for v in (args.max_frames, args.max_tasks)) or args.visualize < 0:
        p.error('Limits must be positive; visualize must be nonnegative')
    if args.output.exists() and any(args.output.iterdir()):
        raise RuntimeError('Use a new empty output directory; existing runs are never overwritten')
    if not args.checkpoint.is_file():
        raise FileNotFoundError(args.checkpoint)
    selection = {k: getattr(args, k) for k in ('max_tasks', 'max_frames', 'task_ids')}
    tasks = load_tasks(args.data_root, args.split, **selection)
    print(f'Fingerprinting {len(tasks)} targets ({args.split})...', flush=True)
    signature = dataset_signature(tasks)
    gpu_ids = args.gpus.split(',') if args.device == 'cuda' else ['cpu']
    if len(set(gpu_ids)) != len(gpu_ids) or any(not x.strip() for x in gpu_ids):
        p.error('GPU IDs must be distinct and nonempty')
    gpu_ids = gpu_ids[:len(tasks)]
    sources = sorted(p for p in REPO.rglob('*') if p.suffix in ('.py', '.yaml', '.json')
                     and not any(x in p.parts for x in ('__pycache__', '.git')))
    sources += [ROOT/'pano_track'/n for n in ('geometry.py', 'metrics.py', 'experiment.py', 'training.py', 'benchmark.py', 'native_protocol.py')]
    inference = {'protocol': 'gasa-v1', 'gasa': config.to_dict(), 'variant': args.variant,
        'checkpoint': str(args.checkpoint.resolve()), 'checkpoint_sha256': sha256(args.checkpoint),
        'source_sha256': {str(s.relative_to(ROOT)): sha256(s) for s in sources},
        'template': 'native MCITrack planar templates; memory crop center normalized modulo image width',
        'initialization': 'planar envelope of visible initial GT, same as existing PanoUAV vision protocol',
        'coordinates': 'circular xywh plus visible planar segments',
        'temporal_state': 'reset all hidden states, track_query and memory at every initialize', 'device': args.device,
        'fps_debug_capture': args.visualize > 0, 'warmup_tracking_frames_per_worker': 2}
    manifest = {'method': 'MCITrack_GASA', 'split': args.split, 'data_root': str(args.data_root.resolve()),
        'dataset_signature': signature, 'selection': selection, 'task_count': len(tasks),
        'partial': any(v is not None for v in selection.values()), 'inference_config': inference,
        'gpus': gpu_ids, 'shards': len(gpu_ids), 'visualize': args.visualize,
        'started_at': datetime.now(timezone.utc).isoformat(), 'status': 'running', 'command': sys.argv}
    write_json(args.output/'config.json', manifest)
    for source in sources:
        target = args.output/'source_snapshot'/source.relative_to(ROOT)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(source.read_bytes())
    processes, logs = [], []
    try:
        for i, gpu in enumerate(gpu_ids):
            logpath = args.output/'logs'/f'worker-{i}.log'
            logpath.parent.mkdir(parents=True, exist_ok=True)
            log = logpath.open('w'); logs.append(log)
            env = dict(os.environ, OMP_NUM_THREADS='1', MKL_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', PYTHONUNBUFFERED='1')
            if args.device == 'cuda':
                env['CUDA_VISIBLE_DEVICES'] = gpu
            command = [sys.executable, '-m', 'gasa.run_benchmark', '--output', str(args.output),
                       '--worker', str(i), '--device', args.device]
            processes.append(subprocess.Popen(command, cwd=REPO, env=env, stdout=log, stderr=subprocess.STDOUT))
        print(f'Started {len(processes)} workers: {args.output}', flush=True)
        while any(proc.poll() is None for proc in processes):
            if any(proc.poll() not in (None, 0) for proc in processes):
                raise RuntimeError(f'Worker failed: inspect {args.output}/logs')
            time.sleep(2)
        if any(proc.returncode for proc in processes):
            raise RuntimeError(f'Worker failed: inspect {args.output}/logs')
        predictions, stats, runtimes = {}, {}, []
        for i in range(len(gpu_ids)):
            shard = json.loads((args.output/'shards'/f'{i}.json').read_text())
            if set(predictions) & set(shard['predictions']):
                raise RuntimeError('Duplicate targets between shards')
            predictions.update(shard['predictions']); stats.update(shard['stats'])
            runtimes.append(shard['runtime'])
        if any(runtime != runtimes[0] for runtime in runtimes):
            raise RuntimeError('Different devices/software between workers; FPS would be incomparable')
        inference['runtime'] = runtimes[0]
        document = {key: manifest[key] for key in ('split', 'data_root', 'dataset_signature', 'inference_config', 'partial')}
        document.update(model='MCITrack_GASA', mode='vision', predictions=predictions)
        write_json(args.output/'predictions.json', document)
        write_json(args.output/'diagnostics.json', stats)
        from .evaluate import evaluate
        report = evaluate(document, tasks, stats, args.output/'metrics')
        manifest['status'] = 'completed'
        print(json.dumps({'partial': manifest['partial'], 'metrics': report['metrics'], 'cost': report['cost']}, indent=2), flush=True)
    except BaseException as exc:
        manifest['status'], manifest['error'] = 'failed', str(exc)
        raise
    finally:
        for proc in processes:
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    proc.kill(); proc.wait()
        for log in logs:
            log.close()
        manifest['finished_at'] = datetime.now(timezone.utc).isoformat()
        write_json(args.output/'config.json', manifest)


if __name__ == '__main__':
    main()
