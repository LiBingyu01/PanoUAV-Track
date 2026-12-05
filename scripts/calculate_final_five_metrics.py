#!/usr/bin/env python3
"""Recompute five metrics from saved predictions; no inference/source changes."""
import argparse
import csv
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import statistics
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from pano_track.geometry import circular_iou
from pano_track.metrics import evaluate_task, aggregate_results, _prediction_segments, _success_auc
from pano_track.training import final_tasks, dataset_signature


def compare(a, b, context):
    if a is None or b is None:
        assert a is None and b is None, (context, a, b)
    else:
        assert math.isclose(a, b, rel_tol=0, abs_tol=1e-8), (context, a, b)


def write_csv(path, rows):
    with path.open('w', newline='') as handle:
        writer=csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader();writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--predictions', required=True, type=Path)
    parser.add_argument('--evaluation', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--model', required=True)
    args = parser.parse_args()
    prediction_path, evaluation_path, OUT = args.predictions, args.evaluation, args.output
    OUT.mkdir(parents=True, exist_ok=True)
    raw=prediction_path.read_bytes()
    document=json.loads(raw)
    provenance={str(prediction_path):hashlib.sha256(raw).hexdigest()}
    raw=evaluation_path.read_bytes()
    saved=json.loads(raw)
    provenance[str(evaluation_path)]=hashlib.sha256(raw).hexdigest()
    tasks=final_tasks(Path(document['data_root']), document['split'], check_files=False)
    signature=dataset_signature(tasks)
    assert signature==document['dataset_signature'], 'Current dataset differs from inference dataset'
    assert document['model']==args.model and document['mode'] in ('vision', 'vl', 'language') and document['split']=='test'
    assert {t.task_id for t in tasks}==set(document['predictions'])==set(saved['per_task'])
    print(f'Verified current dataset signature and all {len(tasks)} target predictions', flush=True)
    rows=[];metric_results=[]
    for index, task in enumerate(tasks, 1):
        predictions=document['predictions'][task.task_id]
        assert len(predictions) in (len(task.frames), len(task.frames)-task.init_frame+1)
        score=evaluate_task(task, predictions, mode=document['mode'])
        for key in ('AUC(%)','PNorm(%)','PAng(%)','tracking_frames'):
            compare(score.as_dict()[key],saved['per_task'][task.task_id][key],(task.task_id,key))
        metric_results.append(score)
        offset=1 if len(predictions)==len(task.frames) else task.init_frame
        seam_ious=[];missing=0;seam_missing=0
        for frame in task.ground_truth[task.init_frame:]:
            if not frame.is_present:
                continue
            value=predictions[frame.frame_id-offset]
            segments=_prediction_segments(value,task.width) if value is not None else ()
            missing+=not bool(segments)
            if frame.crosses_seam:
                gt=tuple(s.xywh for s in frame.segments if s.visible)
                seam_ious.append(circular_iou(segments,gt,task.width,task.height) if segments else 0.0)
                seam_missing+=not bool(segments)
        rows.append({'task_id':task.task_id,'domain':task.domain,'sequence':task.sequence_name,
                     'init_frame':task.init_frame,'sequence_frames':len(task.frames),
                     'tracking_frames':score.tracking_frames,'seam_frames':len(seam_ious),
                     'AUC(%)':score.auc,'PNorm(%)':score.pnorm,'PAng(%)':score.pang,
                     'AUCC(%)':score.auc if seam_ious else None,'AUCS(%)':_success_auc(seam_ious),
                     'missing_predictions_on_valid_frames':missing,'missing_predictions_on_seam_frames':seam_missing})
        if index%100==0 or index==len(tasks):
            print(f'Recomputed {index}/{len(tasks)} targets', flush=True)
    primary=aggregate_results(metric_results)
    for key in ('AUC(%)','PNorm(%)','PAng(%)','tracking_frames'):
        compare(primary[key],saved['metrics'][key],('aggregate',key))
    valid=[r for r in rows if r['tracking_frames']>0]
    seam=[r for r in rows if r['seam_frames']>0]
    assert all(r['tracking_frames']>0 and r['AUCC(%)'] is not None and r['AUCS(%)'] is not None for r in seam)
    metrics={k:primary[k] for k in ('AUC(%)','PNorm(%)','PAng(%)')}
    metrics.update({'AUCC(%)':statistics.fmean(r['AUC(%)'] for r in seam),
                    'AUCS(%)':statistics.fmean(r['AUCS(%)'] for r in seam)})
    # Verify the macro aggregation independently from the evaluator's NumPy mean.
    for key in ('AUC(%)','PNorm(%)','PAng(%)'):
        compare(statistics.fmean(r[key] for r in valid),metrics[key],('independent macro',key))
    counts={'sequences':len({(t.domain,t.sequence_name) for t in tasks}),'total_targets':len(tasks),
            'valid_targets':len(valid),'excluded_no_tracking_frames':len(tasks)-len(valid),
            'tracking_frames':sum(r['tracking_frames'] for r in rows),
            'seam_targets':len(seam),'seam_frames':sum(r['seam_frames'] for r in seam),
            'missing_predictions_on_valid_frames':sum(r['missing_predictions_on_valid_frames'] for r in rows)}
    report={'model':args.model,'mode':document['mode'],'split':document['split'],'data_root':document['data_root'],
            'computed_at_utc':datetime.now(timezone.utc).isoformat(),'metrics':metrics,'counts':counts,
            'dataset_signature':signature,'source_sha256':provenance,
            'inference_config':document['inference_config'],
            'verification':'All five metrics recomputed from predictions. AUC/PNorm/PAng and valid frame counts match saved evaluations for every target and overall to absolute tolerance 1e-8.',
            'protocol':{
                'all_targets':'Equal target weights over targets with visible GT after initialization. No sequence-length filtering.',
                'AUCC':'Full valid post-initialization trajectory AUC of targets with at least one visible seam-split GT frame after initialization; equal target weights.',
                'AUCS':'Success-curve AUC calculated on each seam target\'s visible seam-split post-initialization frames, then averaged equally across the SAME target set as AUCC. No frame pooling.',
                'seam_definition':'Two visible GT segments, as defined by FrameGroundTruth.crosses_seam; independent of predictions.',
                'frame_policy':'Initialization and invisible-GT frames excluded; missing predictions on valid frames count as failure.',
                'AUC':'Circular-IoU success curve, 21 thresholds 0:0.05:1; >0 at threshold 0 and >= at others; trapezoidal integral x100.',
                'PNorm':'Normalized center precision curve area over 0:0.01:0.5, divided by 0.5, x100.',
                'PAng':'Great-circle center angular error <=3 degrees, x100.',
                'source_clips':'All current test entries, including 51/151-frame clips; no merging or deduplicating overlapping source-video clips.'},
            'excluded_targets':[r['task_id'] for r in rows if r['tracking_frames']==0]}
    (OUT/'summary.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n')
    write_csv(OUT/'metrics.csv',[{'Model':args.model,**metrics}])
    write_csv(OUT/'per_target_metrics.csv',rows)
    write_csv(OUT/'seam_targets.csv',seam)
    values=' & '.join(f'{value:.2f}' for value in metrics.values())
    tex=[r'\begin{tabular}{lrrrrr}',r'\hline',
         r'Model & AUC (\%) & $P_{\mathrm{Norm}}$ (\%) & $P_{\mathrm{Ang}}$ (\%) & $\mathrm{AUC}_{\mathrm{C}}$ (\%) & $\mathrm{AUC}_{\mathrm{S}}$ (\%) \\',
         r'\hline',args.model+' & '+values+r' \\',r'\hline',r'\end{tabular}',
         f'% {len(valid)} valid targets; {len(seam)} seam-affected targets; {counts["seam_frames"]} visible post-initialization seam target-frames.',
         '% AUCC: full valid trajectories of seam-affected targets. AUCS: seam-only frames within each target. Both average targets equally.']
    (OUT/'metrics.tex').write_text('\n'.join(tex)+'\n')
    markdown=[f'# {args.model}：五项指标', '', '| 模型 | AUC (%) | PNorm (%) | PAng (%) | AUCC (%) | AUCS (%) |',
              '|---|---:|---:|---:|---:|---:|',f'| {args.model} | '+' | '.join(f'{v:.2f}' for v in metrics.values())+' |','',
              f'数据范围：当前 final_V2/test，{counts["sequences"]} 个序列、{len(tasks)} 个目标；其中 {len(valid)} 个目标有有效跟踪帧。',
              f'AUCC 与 AUCS 使用同一组 {len(seam)} 个跨缝目标，共 {counts["seam_frames"]:,} 个可见跨缝目标帧。',
              '跨缝目标：初始化后至少一帧 GT 有两个同时可见的分段。AUCC 使用这些目标完整轨迹中的有效跟踪帧；AUCS 先在每个目标的跨缝帧上计算，再按目标等权平均。',
              '五项精度均排除初始化帧及不可见 GT 帧；有可见 GT 时缺失预测计为失败。AUC 使用项目 circular IoU；PNorm 是 [0,0.5] 精度曲线归一化面积，PAng 阈值为 3°。',
              '前三项逐目标及总体复算结果与现有评估一致（绝对误差小于 1e-8）。仅对已有预测做 CPU 评分，没有重新推理或改变模型配置。','']
    (OUT/'结果说明.md').write_text('\n'.join(markdown))
    print(json.dumps({'metrics':metrics,'counts':counts,'output':str(OUT)},ensure_ascii=False,indent=2),flush=True)


if __name__=='__main__':
    main()
