"""Real-checkpoint parity against native DUTrack and seam/full-GASA smoke tests."""
import argparse
from pathlib import Path
import sys
import numpy as np

from .factory import ROOT, REPO, build_tracker, DEFAULT_CHECKPOINT
from .settings import GASAConfig, LAPSConfig, SASCConfig
from .io import write_json, sha256
from .run_benchmark import load_tasks, run_task
sys.path.insert(0, str(ROOT))


def main():
    import cv2
    import torch
    from pano_track.adapters.base import _read_rgb
    from pano_track.experiment import build_inference_task
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--frames', type=int, default=8)
    args = parser.parse_args()
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    off = GASAConfig(LAPSConfig(enabled=False), SASCConfig(enabled=False))
    tracker = build_tracker(off)
    from lib.test.tracker.dutrack import DUTrack
    tasks = load_tasks(ROOT/'data/final_V2', 'val', max_frames=args.frames,
                      task_ids=['light/DJI_light_0721_102/track-1',
                                'light/DJI_light_0721_103/track-3'])
    report = {'checkpoint_sha256': sha256(DEFAULT_CHECKPOINT),
              'checkpoint_load': tracker.checkpoint_load, 'targets': {}}
    for task in tasks:
        prompt = build_inference_task(task, 'vl')
        images = [_read_rgb(path) for path in prompt.frames[prompt.init_frame-1:]]
        info = {'init_bbox': list(prompt.init_bbox), 'class': prompt.category}
        def collect(native):
            tracker.initialize(images[0], info)
            boxes = []
            for image in images[1:]:
                result = DUTrack.track(tracker, image, info) if native else tracker.track(image, info)
                boxes.append(list(result['target_bbox']))
            return np.array(boxes)
        tracker.gasa = off
        native = collect(True)
        adapted_off = collect(False)
        error = float(np.max(np.abs(native-adapted_off)))
        np.testing.assert_allclose(adapted_off, native, atol=1e-4, rtol=0)
        tracker.gasa = GASAConfig()
        full, stats = run_task(tracker, prompt, args.output, visual_budget=2)
        # Initialization must erase the just-completed target's temporal query.
        repeated = collect(False)
        predicted = np.array([v['bbox'] for v in full[prompt.init_frame:]])
        repeat_error = float(np.max(np.abs(repeated-predicted)))
        np.testing.assert_allclose(repeated, predicted, atol=1e-4, rtol=0)
        assert stats['model_forwards'] == stats['tracking_frames']
        report['targets'][task.task_id] = {
            'off_vs_native_max_abs_pixels': error,
            'reinitialize_max_abs_pixels': repeat_error, 'full_gasa': stats,
            'native_boxes': native.tolist(), 'gasa_boxes': predicted.tolist()}
    reference = ROOT/'models/01_visual/OSTrack_GASA/gasa'
    report['reference_geometry_identical'] = {
        name: sha256(REPO/'gasa'/name) == sha256(reference/name)
        for name in ('laps.py', 'sasc.py', 'settings.py')}
    assert all(report['reference_geometry_identical'].values())
    report['passed'] = True
    write_json(args.output/'validation.json', report)
    print(f'Passed native parity, temporal reset and full-GASA checks: {args.output}', flush=True)


if __name__ == '__main__':
    main()
