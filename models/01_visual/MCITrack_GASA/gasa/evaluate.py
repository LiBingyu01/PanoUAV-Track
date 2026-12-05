"""Five existing PanoUAV metrics, latitude strata, and measured tracking cost."""
import json
import statistics
from pathlib import Path
import sys
from .factory import ROOT
from .io import write_json, sha256
sys.path.insert(0, str(ROOT))
from pano_track.metrics import evaluate_task, aggregate_results, _prediction_segments, _success_auc
from pano_track.geometry import circular_iou


def mean(values):
    values = [v for v in values if v is not None]
    return statistics.fmean(values) if values else None


def evaluate(document, tasks, stats, output):
    if set(document['predictions']) != {t.task_id for t in tasks} or set(stats) != set(document['predictions']):
        raise ValueError('Missing or unexpected prediction/diagnostic targets')
    per_task, scores = {}, []
    regions = {name: [] for name in ('Equator', 'Middle', 'Polar')}
    seam_scores, seam_full, seam_frames = [], [], 0
    for task in tasks:
        predictions = document['predictions'][task.task_id]
        if len(predictions) != len(task.frames):
            raise ValueError(f'Prediction frame count mismatch: {task.task_id}')
        if any(v is None for v in predictions[task.init_frame-1:]):
            raise ValueError(f'Incomplete inference: {task.task_id}')
        score = evaluate_task(task, predictions, mode='vision')
        scores.append(score)
        overlaps = []
        for gt in task.ground_truth[task.init_frame:]:
            if not gt.is_present:
                continue
            segments = _prediction_segments(predictions[gt.frame_id-1], task.width)
            truth = [s.xywh for s in gt.segments if s.visible]
            iou = circular_iou(segments, truth, task.width, task.height) if segments else 0.
            if gt.crosses_seam:
                overlaps.append(iou)
            box = gt.circular_bbox(task.width, task.height)
            latitude = abs(90 - 180 * (box[1] + box[3]/2) / task.height)
            region = 'Equator' if latitude < 30 else ('Middle' if latitude < 60 else 'Polar')
            regions[region].append(iou)
        per_task[task.task_id] = {**score.as_dict(), 'seam_frames': len(overlaps), 'AUCS(%)': _success_auc(overlaps)}
        if overlaps:
            seam_frames += len(overlaps)
            seam_scores.append(_success_auc(overlaps))
            seam_full.append(score.auc)
    primary = aggregate_results(scores)
    metrics = {k: primary[k] for k in ('AUC(%)', 'PNorm(%)', 'PAng(%)')}
    metrics.update({'AUCC(%)': mean(seam_full), 'AUCS(%)': mean(seam_scores)})
    metrics.update({k: _success_auc(v) for k, v in regions.items()})
    sums = {key: sum(s[key] for s in stats.values()) for key in (
        'tracking_frames', 'model_forwards', 'tracking_seconds', 'initialization_seconds',
        'seam_risk_frames', 'second_forward_frames', 'second_view_selected', 'extra_view_seconds', 'forward_seconds')}
    tracked = sums['tracking_frames']
    metrics['FPS'] = tracked / sums['tracking_seconds'] if sums['tracking_seconds'] else None
    cost = {**sums, 'forwards_per_frame': sums['model_forwards']/tracked if tracked else None,
            'second_forward_fraction': sums['second_forward_frames']/tracked if tracked else None,
            'mean_extra_ms_per_tracking_frame': 1000*sums['extra_view_seconds']/tracked if tracked else None}
    report = {
        'model': 'MCITrack_GASA', 'split': document['split'], 'partial': document['partial'],
        'dataset_signature': document['dataset_signature'], 'inference_config': document['inference_config'],
        'metrics': metrics, 'cost': cost,
        'counts': {'total_targets': len(tasks), 'valid_targets': sum(s.tracking_frames > 0 for s in scores),
                   'valid_tracking_frames': primary['tracking_frames'], 'seam_targets': len(seam_scores),
                   'seam_frames': seam_frames, 'regional_frames': {k: len(v) for k, v in regions.items()}},
        'protocol': {
            'primary': 'AUC/PNorm/PAng use existing pano_track.metrics; equal weight per valid target; initialization/invisible GT excluded.',
            'AUCC': 'Mean full-trajectory AUC over targets with any post-initialization visible two-segment GT frame.',
            'AUCS': 'Per-target seam-frame AUC averaged over the same seam targets; no frame pooling.',
            'regional': 'GT center abs(latitude): Equator <30, Middle [30,60), Polar >=60 degrees. Frame-pooled AUC, matching tools/Geometry_aware_analysis.py. Different weighting from global target-macro AUC.',
            'FPS': 'All tracked frames / summed synchronized track() seconds, including crop, preprocess, all forwards, decision, inverse, diagnostics. Excludes initialization, warmup, JPEG decode, saving. Multi-GPU shard times summed, not aggregate throughput.',
            'empty_subset': 'null (rendered --), never zero.',
        },
        'per_task': per_task,
    }
    write_json(Path(output)/'summary.json', report)
    import csv
    with (Path(output)/'metrics.csv').open('w', newline='') as handle:
        row = {'Model': 'MCITrack_GASA', 'split': document['split'], 'partial': document['partial'], **metrics}
        writer = csv.DictWriter(handle, fieldnames=list(row))
        writer.writeheader()
        writer.writerow(row)
    return report


def main():
    import argparse
    from .run_benchmark import load_tasks
    from pano_track.training import dataset_signature
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run', type=Path, required=True)
    args = p.parse_args()
    manifest = json.loads((args.run/'config.json').read_text())
    document = json.loads((args.run/'predictions.json').read_text())
    tasks = load_tasks(manifest['data_root'], manifest['split'], **manifest['selection'])
    if dataset_signature(tasks) != document['dataset_signature']:
        raise ValueError('Dataset signature differs from saved inference')
    stats = json.loads((args.run/'diagnostics.json').read_text())
    print(json.dumps(evaluate(document, tasks, stats, args.run/'metrics')['metrics'], indent=2))


if __name__ == '__main__':
    main()
