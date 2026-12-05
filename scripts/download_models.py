#!/usr/bin/env python3
"""Fetch the verified upstream repositories; never overwrite existing checkouts."""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import signal
import subprocess

ROOT = Path(__file__).resolve().parents[1]


def run_download(command, env, stream, input_text=None):
    process = subprocess.Popen(command, env=env, stdout=stream, stderr=subprocess.STDOUT,
                               stdin=subprocess.PIPE if input_text else subprocess.DEVNULL,
                               text=True, start_new_session=True)
    try:
        process.communicate(input_text, timeout=900)
    except subprocess.TimeoutExpired:
        os.killpg(process.pid, signal.SIGTERM)
        try:
            process.communicate(timeout=5)
        except subprocess.TimeoutExpired:
            os.killpg(process.pid, signal.SIGKILL)
            process.communicate()
        raise
    if process.returncode:
        raise subprocess.CalledProcessError(process.returncode, command)


def fetch(model):
    dest = ROOT / model['path']
    if not model.get('repository'):
        return {'name': model['name'], 'status': model['status']}
    log = ROOT / 'logs' / (model['name'] + '.download.log')
    log.parent.mkdir(exist_ok=True)
    env = dict(os.environ, GIT_TERMINAL_PROMPT='0', GIT_LFS_SKIP_SMUDGE='1')
    try:
        if not dest.exists():
            dest.parent.mkdir(parents=True, exist_ok=True)
            temporary = dest.with_name(dest.name + '.partial')
            if temporary.exists():
                raise RuntimeError(f'Incomplete download exists: {temporary}; inspect before retry')
            with log.open('w') as stream:
                sparse = model.get('sparse_checkout', [])
                command = ['git', '-c', 'http.version=HTTP/1.1', 'clone', '--depth', '1']
                if sparse:
                    command += ['--filter=blob:none', '--no-checkout']
                run_download(command + [model['repository'], str(temporary)], env, stream)
                if sparse:
                    run_download(['git', '-c', 'http.version=HTTP/1.1', '-C', str(temporary),
                                  'sparse-checkout', 'set', '--no-cone', '--stdin'], env, stream,
                                 '\n'.join(sparse) + '\n')
                    run_download(['git', '-C', str(temporary), 'checkout'], env, stream)
            temporary.rename(dest)
        if not (dest / '.git').exists():
            raise RuntimeError(f'Refusing to overwrite non-git directory {dest}')
        def git(*args):
            return subprocess.check_output(['git', '-C', str(dest), *args], text=True).strip()
        origin = git('remote', 'get-url', 'origin')
        if origin.removesuffix('.git') != model['repository'].removesuffix('.git'):
            raise RuntimeError(f'Unexpected remote: {origin}')
        tracked = git('ls-files').splitlines()
        lfs = git('lfs', 'ls-files') if subprocess.run(['git', 'lfs', 'version'],
                        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL).returncode == 0 else None
        python_files = sum(f.endswith('.py') for f in tracked)
        sparse_file = dest / '.git/info/sparse-checkout'
        return dict(name=model['name'], status='downloaded' if python_files else 'repository_only', path=model['path'],
                    repository=origin, commit=git('rev-parse', 'HEAD'),
                    commit_date=git('log', '-1', '--format=%cI'),
                    files=len(tracked), python_files=python_files,
                    submodules=git('submodule', 'status'), lfs_files=lfs,
                    sparse_checkout=sparse_file.read_text().splitlines() if sparse_file.exists() else [],
                    weights_downloaded_separately=False,
                    bundled_weight_files=[f for f in tracked if f.endswith(('.pt', '.pth', '.pth.tar', '.safetensors'))])
    except Exception as exc:
        return dict(name=model['name'], status='download_failed', error=str(exc), log=str(log.relative_to(ROOT)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', action='append', help='Repeat to select models; default: all')
    parser.add_argument('--workers', type=int, default=4)
    args = parser.parse_args()
    if not 1 <= args.workers <= 8:
        parser.error('--workers must be between 1 and 8')
    models = json.loads((ROOT / 'manifests/models.json').read_text())['models']
    if args.model:
        unknown = set(args.model) - {m['name'] for m in models}
        if unknown:
            parser.error(f'Unknown model(s): {sorted(unknown)}')
        models = [m for m in models if m['name'] in args.model]
    lockfile = ROOT / 'manifests/download.lock.json'
    previous = json.loads(lockfile.read_text())['models'] if lockfile.exists() else []
    records = {r['name']: r for r in previous}
    failed = False
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for future in as_completed([pool.submit(fetch, m) for m in models]):
            result = future.result()
            records[result['name']] = result
            failed |= result['status'] == 'download_failed'
            print(f"{result['name']}: {result['status']}", flush=True)
            payload = {'generated_at': datetime.now(timezone.utc).isoformat(),
                       'models': sorted(records.values(), key=lambda r: r['name'])}
            temporary = lockfile.with_suffix('.tmp')
            temporary.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + '\n')
            temporary.replace(lockfile)
    raise SystemExit(1 if failed else 0)


if __name__ == '__main__':
    main()
