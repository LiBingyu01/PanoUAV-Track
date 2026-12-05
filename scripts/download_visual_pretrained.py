#!/usr/bin/env python3
"""Download public full tracker checkpoints with validated resumable ranges."""

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import json
from pathlib import Path
import time
import zipfile
import shutil

import requests

ROOT = Path(__file__).resolve().parents[1]


def download(name, record, workers):
    destination = ROOT / 'checkpoints_pretrained' / name / record['file']
    destination.parent.mkdir(parents=True, exist_ok=True)
    size = record['bytes']
    expected_hash = record.get('sha256')
    if destination.is_file():
        digest = hashlib.file_digest(destination.open('rb'), 'sha256').hexdigest()
        if destination.stat().st_size != size or (expected_hash and digest != expected_hash):
            raise ValueError(f'Existing checkpoint fails validation: {destination}')
        print(f'{name}: already downloaded sha256={digest}', flush=True)
        return
    if record.get('archive_drive_id'):
        # Some official releases package the complete tracker inside a ZIP.
        # Reuse the same validated range downloader, then extract only the
        # explicitly recorded member to the final checkpoint filename.
        archive_record = {
            'file': record['archive_file'], 'drive_id': record['archive_drive_id'],
            'bytes': record['archive_bytes'], 'sha256': record['archive_sha256'],
        }
        download(name, archive_record, workers)
        archive = destination.parent / record['archive_file']
        temporary = destination.with_suffix(destination.suffix + '.part')
        with zipfile.ZipFile(archive) as bundle:
            member = bundle.getinfo(record['archive_member'])
            if member.file_size != size:
                raise ValueError(f'{name}: archived checkpoint has an unexpected size')
            with bundle.open(member) as source, temporary.open('wb') as output:
                shutil.copyfileobj(source, output)
        with temporary.open('rb') as source:
            digest = hashlib.file_digest(source, 'sha256').hexdigest()
        if temporary.stat().st_size != size or (expected_hash and digest != expected_hash):
            raise ValueError(f'{name}: extracted checkpoint checksum/size mismatch')
        temporary.replace(destination)
        print(f'{name}: extracted complete checkpoint sha256={digest}', flush=True)
        return
    chunks = destination.parent / (record['file'] + '.chunks')
    chunks.mkdir(exist_ok=True)
    block_size = 4 * 1024 * 1024
    ranges = [(start, min(start+block_size, size)-1) for start in range(0, size, block_size)]

    def fetch(bounds):
        start, end = bounds
        chunk = chunks / str(start)
        if chunk.is_file() and chunk.stat().st_size == end-start+1:
            return
        last_error = None
        for attempt in range(5):
            try:
                response = requests.get('https://drive.usercontent.google.com/download',
                    params={'id': record['drive_id'], 'export': 'download', 'confirm': 't'},
                    headers={'Range': f'bytes={start}-{end}'}, timeout=(20, 90))
                response.raise_for_status()
                content_range = f'bytes {start}-{end}/{size}'
                if response.status_code != 206 or response.headers.get('Content-Range') != content_range:
                    raise ValueError(f'Incorrect range response: {response.status_code}, {response.headers.get("Content-Range")}')
                if len(response.content) != end-start+1:
                    raise ValueError('Truncated chunk')
                temporary = chunk.with_suffix('.part')
                temporary.write_bytes(response.content)
                temporary.replace(chunk)
                return
            except (requests.RequestException, ValueError) as exc:
                last_error = exc
                time.sleep(min(2**attempt, 10))
        raise RuntimeError(f'{name}: range {bounds} failed: {last_error}')

    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(fetch, bounds) for bounds in ranges]
        for index, future in enumerate(as_completed(futures), 1):
            future.result()
            if index % 10 == 0 or index == len(ranges):
                print(f'{name}: {index}/{len(ranges)} chunks', flush=True)
    temporary = destination.with_suffix(destination.suffix+'.assembling')
    digest = hashlib.sha256()
    with temporary.open('wb') as output:
        for start, end in ranges:
            content = (chunks / str(start)).read_bytes()
            output.write(content)
            digest.update(content)
    if temporary.stat().st_size != size or (expected_hash and digest.hexdigest() != expected_hash):
        raise ValueError(f'{name}: checkpoint checksum/size mismatch')
    temporary.replace(destination)
    for start, end in ranges:
        (chunks / str(start)).unlink()
    chunks.rmdir()
    print(f'{name}: complete sha256={digest.hexdigest()}', flush=True)


def main():
    records = json.loads((ROOT / 'configs/visual_pretrained.json').read_text())['models']
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--models', nargs='+', choices=records, default=list(records))
    parser.add_argument('--workers', type=int, default=12)
    args = parser.parse_args()
    if args.workers < 1:
        parser.error('--workers must be positive')
    for name in args.models:
        download(name, records[name], args.workers)


if __name__ == '__main__':
    main()
