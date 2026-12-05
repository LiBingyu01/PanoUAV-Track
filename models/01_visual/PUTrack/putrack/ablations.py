"""22 fixed presets, validation selection, batch inference, and honest LaTeX tables."""
import argparse
from dataclasses import replace
import json
from pathlib import Path
import subprocess
import sys
from .factory import REPO, ROOT, DEFAULT_CHECKPOINT, DEFAULT_VARIANT
from .settings import PUTrackConfig, LAPSConfig, SASCConfig
from .io import write_json, sha256

FIXED = (1., 1.1, 1.2, 1.25, 1.3, 1.4, 1.5)
ADAPTIVE = (1.25, 1.5, 1.75, 2.)
SEAM = ('constant', 'replicate', 'reflection', 'periodic_nearest', 'periodic_bilinear', 'bfov', 'dual_view')


def presets():
    off = LAPSConfig(enabled=False)
    disabled = SASCConfig(enabled=False)
    values = {
        'components/baseline': PUTrackConfig(off, disabled),
        'components/laps': PUTrackConfig(LAPSConfig(), disabled),
        'components/sasc': PUTrackConfig(off, SASCConfig()),
        'components/full_putrack': PUTrackConfig(),
    }
    for alpha in FIXED:
        values[f'expansion/fixed_{alpha:.2f}'] = PUTrackConfig(LAPSConfig(strategy='fixed', fixed_alpha=alpha), SASCConfig())
    for alpha in ADAPTIVE:
        values[f'expansion/adaptive_{alpha:.2f}'] = PUTrackConfig(LAPSConfig(alpha_max=alpha), SASCConfig())
    for i, method in enumerate(SEAM):
        values[f'seam/S{i}_{method}'] = PUTrackConfig(off, SASCConfig(method=method))
    return values


def identity(report):
    c = report['inference_config']
    return {k: c[k] for k in ('protocol', 'checkpoint_sha256', 'variant', 'source_sha256')}


def read_report(root, split, name, required=False):
    directory = Path(root)/split/name
    path = directory/'metrics/summary.json'
    if not path.exists():
        if required:
            raise ValueError(f'Missing complete result: {path}')
        return None
    value = json.loads(path.read_text())
    manifest = json.loads((directory/'config.json').read_text())
    if value['partial'] or value['split'] != split or manifest['status'] != 'completed':
        if required:
            raise ValueError(f'Partial, mismatched, or unfinished result: {directory}')
        return None
    if value['inference_config']['fps_debug_capture']:
        if required:
            raise ValueError('Disable --visualize for official comparisons')
        return None
    return value


def verify_comparable(reports):
    reference = None
    for name, report in reports.items():
        if report is None:
            continue
        current = (identity(report), report['dataset_signature'], report['inference_config'].get('runtime'))
        if reference is not None and current != reference:
            raise ValueError(f'Mixed checkpoint/source/dataset in comparison: {name}')
        reference = current


def select_validation(root, output):
    expected = {k: v for k, v in presets().items() if k.startswith('expansion/')}
    reports = {k: read_report(root, 'val', k, required=True) for k in expected}
    verify_comparable(reports)
    for name, config in expected.items():
        if reports[name]['inference_config']['putrack'] != config.to_dict():
            raise ValueError(f'Config differs from preregistered expansion grid: {name}')
    selected = {}
    for strategy in ('fixed', 'adaptive'):
        rows = [(name, r) for name, r in reports.items() if f'/{strategy}_' in name]
        if any(r['metrics']['AUC(%)'] is None for _, r in rows):
            raise ValueError('Validation AUC is unavailable')
        # Deterministic tie break: smaller expansion cap/factor.
        best, report = max(rows, key=lambda item: (item[1]['metrics']['AUC(%)'], -float(item[0].rsplit('_', 1)[1])))
        selected[strategy] = {'preset': best, 'val_auc': report['metrics']['AUC(%)'],
                              'putrack': report['inference_config']['putrack']}
    first = next(iter(reports.values()))
    record = {'selection_split': 'val', 'objective': 'target-macro AUC; ties choose smaller alpha',
              'selected': selected, 'identity': identity(first), 'dataset_signature': first['dataset_signature'],
              'grid': {name: {'putrack': r['inference_config']['putrack'], 'val_auc': r['metrics']['AUC(%)'],
                              'summary_sha256': sha256(Path(root)/'val'/name/'metrics/summary.json')}
                       for name, r in reports.items()}}
    write_json(output, record)
    return record


def write_tables(root, output):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    all_presets = presets()
    reports = {name: read_report(root, 'test', name) for name in all_presets}
    verify_comparable(reports)
    # Any available results must correspond to their row's intervention. LAPS
    # component caps may be validation-selected, but must agree with each other.
    component_laps = None
    for name, r in reports.items():
        if r is None:
            continue
        actual, expected = r['inference_config']['putrack'], all_presets[name].to_dict()
        if name in ('components/laps', 'components/full_putrack'):
            expected['laps'] = actual['laps']
            if not actual['laps']['enabled'] or actual['laps']['strategy'] != 'latitude_adaptive':
                raise ValueError('Component experiment requires adaptive LAPS')
            if component_laps is not None and actual['laps'] != component_laps:
                raise ValueError('LAPS parameters differ between component rows')
            component_laps = actual['laps']
        if actual != expected:
            raise ValueError(f'Unexpected row configuration: {name}')
    def numbers(name, keys):
        r = reports[name]
        return ' & '.join('--' if r is None or r['metrics'].get(k) is None else f'{r["metrics"][k]:.2f}' for k in keys)
    def table(filename, caption, label, columns, heading, rows):
        lines = [r'\begin{table*}[t]', r'\centering', r'\caption{'+caption+'}', r'\label{'+label+'}',
                 r'\small', r'\setlength{\tabcolsep}{6pt}', r'\renewcommand{\arraystretch}{1.1}',
                 r'\begin{tabular}{'+columns+'}', r'\toprule', heading+r' \\', r'\midrule',
                 *rows, r'\bottomrule', r'\end{tabular}', r'\end{table*}']
        (output/filename).write_text('\n'.join(lines)+'\n')
    keys = ('AUC(%)', 'AUCC(%)', 'AUCS(%)', 'FPS')
    rows = [label+' & '+numbers('components/'+name, keys)+r' \\' for name, label in
            [('baseline', 'OSTrack'), ('laps', '+ LAPS'), ('sasc', '+ SASC'), ('full_putrack', '+ Full PUTrack')]]
    table('components.tex', r'Component ablation of PUTrack. All rows use the same checkpoint and original template.',
          'tab:putrack_components', 'lrrrr', r'Method & AUC $\uparrow$ & AUCC $\uparrow$ & AUCS $\uparrow$ & FPS $\uparrow$', rows)
    rows = []
    for strategy, grid, parameter in [('fixed', FIXED, r'\alpha'), ('adaptive', ADAPTIVE, r'\alpha_{\max}')]:
        if rows:
            rows.append(r'\midrule')
        for alpha in grid:
            name = f'expansion/{strategy}_{alpha:.2f}'
            rows.append(('Fixed' if strategy == 'fixed' else 'Latitude-Adaptive') + f' & ${parameter}={alpha:.2f}$ & '+
                        numbers(name, ('AUC(%)', 'Equator', 'Middle', 'Polar'))+r' \\')
    table('expansion.tex', r'Analysis of horizontal search expansion in PUTrack. SASC periodic bilinear sampling is enabled for all variants. The grid is fixed in advance; parameter selection uses validation AUC. Global AUC averages targets; regional AUC pools valid frames under the existing regional protocol.',
          'tab:putrack_expansion', 'll|rrrr', r'Strategy & Parameter & Test AUC $\uparrow$ & Equator $\uparrow$ & Middle $\uparrow$ & Polar $\uparrow$', rows)
    labels = ('Constant Padding', 'Border Replication', 'Reflection Padding', 'Periodic Nearest', 'Periodic Bilinear', 'BFoV Reprojection', 'Dual-view Search')
    rows = [f'S{i} & {label} & '+('1--2' if i == 6 else '1')+' & '+numbers(f'seam/S{i}_{SEAM[i]}', keys)+r' \\'
            for i, label in enumerate(labels)]
    table('seam.tex', r'Comparison of seam-aware search cropping. All methods use the same pretrained checkpoint and original template with LAPS disabled. S6 performs a second forward only on seam-risk frames with a distinct valid periodic crop, and selects by valid support and response PSR. FPS includes all executed forwards.',
          'tab:seam_crop', 'llc|rrrr', r'ID & Cropping Strategy & Forward & AUC $\uparrow$ & AUCC $\uparrow$ & AUCS $\uparrow$ & FPS $\uparrow$', rows)
    write_json(output/'rows.json', {name: None if r is None else {'metrics': r['metrics'], 'cost': r['cost'],
        'putrack': r['inference_config']['putrack']} for name, r in reports.items()})


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest='action', required=True)
    sub.add_parser('list')
    generate = sub.add_parser('configs')
    generate.add_argument('--output', type=Path, default=REPO/'configs')
    run = sub.add_parser('run')
    run.add_argument('--suite', choices=('components', 'expansion', 'seam', 'all'), required=True)
    run.add_argument('--split', choices=('val', 'test'), default='val')
    run.add_argument('--results', type=Path, required=True)
    run.add_argument('--selection', type=Path, help='Frozen validation selection; required for expansion test runs')
    run.add_argument('--gpus', default='0')
    run.add_argument('--checkpoint', type=Path, default=DEFAULT_CHECKPOINT)
    run.add_argument('--data-root', type=Path, default=ROOT/'data/final_V2')
    run.add_argument('--variant', default=DEFAULT_VARIANT)
    run.add_argument('--max-tasks', type=int)
    run.add_argument('--max-frames', type=int)
    run.add_argument('--execute', action='store_true', help='Without this flag, only write the concrete execution plan')
    selection = sub.add_parser('select')
    selection.add_argument('--results', type=Path, required=True)
    selection.add_argument('--output', type=Path, required=True)
    table = sub.add_parser('tables')
    table.add_argument('--results', type=Path, required=True)
    table.add_argument('--output', type=Path, required=True)
    args = p.parse_args()
    values = presets()
    if args.action == 'list':
        for name, config in values.items():
            print(name, json.dumps(config.to_dict()))
    elif args.action == 'configs':
        for name, config in values.items():
            write_json(args.output/(name+'.json'), config.to_dict())
        write_json(args.output/'default.json', PUTrackConfig().to_dict())
    elif args.action == 'select':
        print(json.dumps(select_validation(args.results, args.output)['selected'], indent=2))
    elif args.action == 'tables':
        write_tables(args.results, args.output)
    else:
        frozen = json.loads(args.selection.read_text()) if args.selection else None
        partial = args.max_frames is not None or args.max_tasks is not None
        if args.split == 'test' and args.suite in ('expansion', 'all') and not partial and frozen is None:
            p.error('Run full expansion validation, then select, and pass --selection before formal test')
        if frozen:
            if frozen['selection_split'] != 'val' or frozen['identity']['checkpoint_sha256'] != sha256(args.checkpoint):
                raise ValueError('Invalid selection or different checkpoint')
            if frozen['identity']['variant'] != args.variant:
                raise ValueError('Selected variant differs')
            for name, digest in frozen['identity']['source_sha256'].items():
                if sha256(ROOT/name) != digest:
                    raise ValueError(f'Source changed since validation: {name}')
        selected = {k: v for k, v in values.items() if args.suite == 'all' or k.startswith(args.suite+'/')}
        commands = []
        for name, config in selected.items():
            if frozen and name in ('components/laps', 'components/full_putrack'):
                config = replace(config, laps=PUTrackConfig.from_dict(frozen['selected']['adaptive']['putrack']).laps)
            config_path = args.results.resolve()/'planned_configs'/args.split/(name+'.json')
            write_json(config_path, config.to_dict())
            directory = args.results.resolve()/args.split/name
            command = [sys.executable, '-m', 'putrack.run_benchmark', '--output', str(directory),
                       '--config', str(config_path), '--split', args.split, '--gpus', args.gpus,
                       '--checkpoint', str(args.checkpoint.resolve()), '--data-root', str(args.data_root.resolve()),
                       '--variant', args.variant]
            for option in ('max_tasks', 'max_frames'):
                if getattr(args, option) is not None:
                    command += ['--'+option.replace('_', '-'), str(getattr(args, option))]
            commands.append({'preset': name, 'command': command, 'cwd': str(REPO)})
        plan = {'suite': args.suite, 'split': args.split, 'partial': partial, 'validation_selection': frozen, 'runs': commands}
        write_json(args.results/f'plan_{args.split}_{args.suite}.json', plan)
        print(f'{len(commands)} runs planned in {args.results}', flush=True)
        if args.execute:
            for row in commands:
                subprocess.run(row['command'], cwd=row['cwd'], check=True)


if __name__ == '__main__':
    main()
