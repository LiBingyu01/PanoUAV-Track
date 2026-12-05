#!/usr/bin/env python3
"""Validate and summarize the fixed-clip, single-GPU FPS measurements."""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import statistics


def regime(entry):
    return 'zero-shot' if 'zero_shot' in entry['id'] else 'in-domain'


def write_csv(path, rows):
    if not rows:
        return
    with path.open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def summarize(root):
    plan = json.loads((root/'plan.json').read_text())
    plan_digest = hashlib.sha256((root/'plan.json').read_bytes()).hexdigest()
    entries = plan['experiments']
    rows, by_id = [], {}
    for entry in entries:
        path = root/'runs'/(entry['id'].replace('/', '__')+'.json')
        if not path.is_file():
            raise RuntimeError('Measurement is incomplete: '+entry['id'])
        d = json.loads(path.read_text())
        assert d['status'] == 'completed' and d['id'] == entry['id']
        assert d['plan_sha256'] == plan_digest, entry['id']
        records = d['records']
        expected = {(t['task_id'], r) for t in plan['tasks'] for r in range(plan['repetitions'])}
        assert {(r['task_id'], r['repetition']) for r in records} == expected
        assert len(records) == len(expected)
        for r in records:
            assert r['frames'] == plan['tracking_frames'] and math.isfinite(r['seconds']) and r['seconds'] > 0
            assert 0 <= r['missing_predictions'] <= r['frames']
            if r['frame_seconds']:
                assert len(r['frame_seconds']) == r['frames']
                assert all(math.isfinite(t) and t > 0 for t in r['frame_seconds'])
                assert math.isclose(sum(r['frame_seconds']), r['seconds'], rel_tol=1e-12)
            else:
                assert entry['model'] == 'SAM2Long'
        frames = sum(r['frames'] for r in records)
        seconds = sum(r['seconds'] for r in records)
        assert d['tracking_frames'] == frames
        assert math.isclose(d['FPS'], frames/seconds, rel_tol=1e-12)
        repeat_fps = [sum(r['frames'] for r in records if r['repetition'] == i)/sum(r['seconds'] for r in records if r['repetition'] == i) for i in range(plan['repetitions'])]
        assert all(math.isclose(x,y,rel_tol=1e-12) for x,y in zip(repeat_fps,d['repeat_fps']))
        assert math.isclose(statistics.stdev(repeat_fps), d['repeat_fps_std'], abs_tol=1e-12)
        assert d['environment']['device'] == 'NVIDIA H100 80GB HBM3'
        assert not d['environment']['tf32'] and d['environment']['torch_threads'] == 1
        precision = {'DTPTrack':'FP16 AMP','SAM3.1':'BF16 AMP','MVLM':'FP32 / FP16 CLIP','UETrack':'FP32 / FP16 CLIP'}.get(entry['model'], 'FP32')
        if entry['model'] == 'DTPTrack':
            assert d['environment']['precision'] == 'native FP16 autocast'
        by_id[entry['id']] = d
        rows.append({'experiment':entry['id'], 'model':entry['model'], 'weights':regime(entry),
            'input':d['mode'], 'precision':precision,
            'FPS':d['FPS'], 'repeat_FPS_std':d['repeat_fps_std'],
            'repeat_FPS_CV_percent':100*d['repeat_fps_std']/d['FPS'],
            'ms_per_frame':d['latency_ms'], 'tracking_frames':frames,
            'initialization_seconds_mean':statistics.mean(r['initialization_seconds'] for r in records),
            'missing_predictions':sum(r['missing_predictions'] for r in records),
            'identical_repeat_predictions':all(len({r['prediction_sha256'] for r in records if r['task_id']==t['task_id']})==1 for t in plan['tasks']),
            'execution':'sequence throughput' if entry['model']=='SAM2Long' else 'online frame tracking',
            'checkpoint_sha256':d['checkpoint_sha256'], 'record':str(path.relative_to(root))})
    write_csv(root/'summary.csv', rows)
    repo = Path(__file__).resolve().parents[1]
    legacy = []
    for entry in entries:
        source = repo / entry.get('evaluation',entry['summary'])
        old = json.loads(source.read_text())['metrics'].get('FPS')
        legacy.append({'experiment':entry['id'], 'historical_FPS':old,
            'new_fixed_clip_FPS':by_id[entry['id']]['FPS'],
            'historical_source':str(source.relative_to(repo)),
            'comparison_note':'Different timing boundaries, workloads and environments; not a speedup measurement.'})
    write_csv(root/'historical_fps_reference.csv', legacy)
    hardware = json.loads((root/'hardware.json').read_text())
    (root/'summary.json').write_text(json.dumps({'protocol':plan['protocol'], 'hardware':hardware,
        'models':len({e['model'] for e in entries}), 'configurations':len(rows), 'results':rows},indent=2)+'\n')

    pairs = []
    for entry in entries:
        if entry['kind'] != 'gasa':
            continue
        base = 'OSTrack' if entry['model'] == 'PUTrack' else entry['model'].removesuffix('_GASA')
        baseline_id = ('zero_shot/' if regime(entry)=='zero-shot' else 'trained/') + base
        a,b = by_id[entry['id']],by_id[baseline_id]
        assert a['checkpoint_sha256'] == b['checkpoint_sha256'], entry['id']
        pairs.append({'model':entry['model'], 'weights':regime(entry), 'baseline':base,
            'baseline_FPS':b['FPS'], 'adapted_FPS':a['FPS'], 'FPS_change_percent':100*(a['FPS']/b['FPS']-1),
            'baseline_repeat_FPS_std':b['repeat_fps_std'], 'adapted_repeat_FPS_std':a['repeat_fps_std'],
            'baseline_ms':b['latency_ms'], 'adapted_ms':a['latency_ms'],
            'extra_ms_per_frame':a['latency_ms']-b['latency_ms'],
            'latency_change_percent':100*(a['latency_ms']/b['latency_ms']-1),
            'same_checkpoint':True})
    write_csv(root/'gasa_overhead.csv', pairs)

    # Paired columns contain pooled FPS and the SD of three repeat-level FPS values.
    models = sorted({e['model'] for e in entries}, key=lambda m:(m.removesuffix('_GASA'),m.endswith('_GASA')))
    lookup = {(r['model'],r['weights']):r for r in rows}
    def cell(model, weights, tex=False):
        row = lookup.get((model,weights))
        if row is None:
            return '--'
        pm = r'$\pm$' if tex else '±'
        return f"{row['FPS']:.2f} {pm} {row['repeat_FPS_std']:.2f}"
    def name(model, tex=False):
        text = model.replace('_GASA','+GASA')
        return text+(r'$^{\dagger}$' if tex else ' †') if model=='SAM2Long' else text
    lines = [r'\begin{table}[t]',r'\centering',r'\scriptsize',
        r'\caption{Inference speed on PanoUAV-Track with one NVIDIA H100 80GB GPU and batch size one. All configurations track 200 frames from each of three fixed $1920\times960$ clips, repeated three times after warmup. Synchronized timing covers decoded CPU RGB input through CPU box output; initialization and file decoding are excluded. Native precision is listed explicitly. Values are pooled FPS $\pm$ the standard deviation of repeat-level FPS. $\dagger$ denotes offline sequence throughput.}',
        r'\label{tab:fair_fps}',r'\resizebox{\columnwidth}{!}{%',r'\begin{tabular}{l|l|rr}',r'\hline',
        r'Method & Precision & Zero-shot & In-domain \\',r'\hline']
    for model in models:
        precision = next(r['precision'] for r in rows if r['model']==model)
        lines.append(f'{name(model,True)} & {precision} & {cell(model,"zero-shot",True)} & {cell(model,"in-domain",True)} '+r'\\')
    lines += [r'\hline',r'\end{tabular}%',r'}',r'\end{table}']
    (root/'fps_table.tex').write_text('\n'.join(lines)+'\n')
    table = ['| Method | Precision | Zero-shot FPS | In-domain FPS |', '|---|---|---:|---:|']
    for model in models:
        precision = next(r['precision'] for r in rows if r['model']==model)
        table.append(f'| {name(model)} | {precision} | {cell(model,"zero-shot")} | {cell(model,"in-domain")} |')
    readme = """# Single-GPU inference speed

These measurements cover all 22 tracker implementations in the four numbered categories under `models/`, with 34 checkpoint configurations. The shared `models/dependencies/Vim` package is measured as part of its dependent tracker, not as a standalone tracker. Measurements cover complete tracking work from an already decoded CPU RGB image to the CPU bounding box. This fixed-clip speed benchmark does not recompute tracking accuracy or replace full-test prediction files.

## Measurement protocol

- Hardware: one NVIDIA H100 80GB HBM3 (GPU 0), Intel Xeon Platinum 8468. PyTorch 2.6.0+cu124. Experiments run sequentially without competing GPU compute processes; this is not aggregate eight-GPU throughput. Detailed hardware information is in `hardware.json`.
- Inputs: the same three 1920×960 clips, one each from daytime, nighttime, and simulation; 200 tracking frames after initialization per clip, batch size one, three repetitions (1,800 timed target frames per configuration). Clips were selected lexicographically from eligible targets before timing; identities are in `plan.json`.
- Warmup: a separate 20-frame pass, followed by fresh per-target tracker initialization. State, templates and temporal memory are reset between targets and repetitions. Native online update policies remain enabled.
- Included: CPU cropping, resizing and normalization, CPU-to-GPU transfer, network inference, template/state updates and any language generation invoked during tracking, coordinate recovery, mask-to-box conversion, CPU output, and CUDA synchronization. Each online frame is synchronized before and after the timed call.
- Excluded: checkpoint loading, image-file decoding, first-frame initialization, warmup and output-file writing. Initialization times are reported separately in `summary.csv`. Missing predictions still count in both timed frames and elapsed time.
- Precision: preserve the native inference path. DTPTrack uses its configured FP16 autocast; SAM3.1 uses native BF16 autocast with FP16 preprocessed images. MVLM and UETrack retain their native FP16 CLIP text encoders alongside the FP32 tracking network; the remaining adapters use FP32. TF32, cuDNN benchmarking and `torch.compile` are disabled. Native CUDA/Triton kernels remain enabled. Consequently, this is a comparison of native implementations under common timing boundaries, not an identical-precision architecture benchmark. Dependency versions are recorded per run.
- Aggregation: `FPS = total timed frames / total tracking seconds`. The ± value is the sample standard deviation of the three repetition-level pooled FPS values, not a confidence interval. Model input crop sizes remain those of the saved experiment configurations.

SAM2Long † chooses memory paths over a complete clip. Its number includes native whole-clip propagation, final path selection and mask-to-box conversion; it is sequence throughput and must not be interpreted as online response FPS. SAM preprocessing is performed on demand within the timed region so that excluding disk decoding does not also exclude resizing and normalization. SAM2Long retains the existing CPU mask-offload behavior.

The optional SAM2 `_C` connected-component extension is absent in this environment. SAM2.1 therefore uses its upstream fallback that skips hole filling, matching the recorded original experiment. This implementation detail is part of the measured configuration; an installation with that extension enabled may have different output and timing.

These fixed-clip measurements do not estimate the FPS of the entire test split. Runtime can depend on sequence length, predicted target size, memory growth and conditional online updates. CPU affinity uses the host's allowed CPU set, GPU clocks are not locked, and all three repeats are retained; the reported variability should be considered when interpreting small differences.

## Results

""" + '\n'.join(table) + """

`--` means that the experiment index contains no checkpoint in that regime. LETrack uses the separately obtained official checkpoint; its absolute source location and SHA-256 are recorded. DTPTrack additionally requires the frozen DINOv2 backbone, whose hash is included in its run record.

## Files and reproduction

- `summary.csv` / `summary.json`: numeric results, initialization time, missing-output count and checkpoint identity.
- `gasa_overhead.csv`: paired baseline/adapted FPS and added milliseconds per frame. Every pair is checked to use the same checkpoint; negative changes should be interpreted together with repeat variation.
- `historical_fps_reference.csv`: original reported FPS alongside the new measurements, with an explicit non-comparability note; these differences are not model speedups.
- `fps_table.tex`: LaTeX table with precision and offline-throughput labels (requires `graphicx`).
- `runs/*.json`: all nine trial records, per-frame times (except offline SAM2Long), repeat aggregates, versions, configuration and source hashes.
- `plan.json`: exact clips, experiment identifiers, checkpoints and timing protocol.
- `source_manifest.json`: SHA-256 identities of the current model, adapter and configuration files used by this benchmark.
- `implementation_notes.json`: native precision, optional-kernel behavior and PUTrack equivalence details.

Run from the repository root with the environment required by the selected model. Reserve one otherwise idle GPU and run one model process at a time:

```bash
CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \\
  python scripts/benchmark_fps.py --plan results/FPS_fair/plan.json \\
  --experiment zero_shot/OSTrack --output /tmp/ostrack_fps.json
```

The worker uses the **current** code under `models/` and the checkpoint/configuration selected by the experiment index. `--data-root` and `--checkpoint` override local paths when needed. Each model runs in a separate Python process to isolate upstream `lib` packages. Package versions used for each measured configuration are available in its run JSON. Original accuracy-result FPS values used different timing boundaries and should not be mixed with this table.

To regenerate and validate the tables after all indexed measurements are present:

```bash
python scripts/summarize_fps.py --results results/FPS_fair
```
"""
    (root/'README.md').write_text(readme)
    print(f'Validated {len(rows)} configurations, {len(models)} models, {len(pairs)} matched-checkpoint pairs.')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--results', type=Path, required=True)
    summarize(parser.parse_args().results)
