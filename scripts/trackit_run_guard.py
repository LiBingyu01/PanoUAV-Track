#!/usr/bin/env python3
"""Bind a Trackit run directory to native planar inputs before execution."""
import argparse
import json
from pathlib import Path
import sys
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from pano_track.native_protocol import inference_config


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-root', type=Path, required=True)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--data-root', type=Path, required=True)
    parser.add_argument('--phase', required=True)
    parser.add_argument('--max-tasks', default='')
    args = parser.parse_args()
    context = SimpleNamespace(model='DTPTrack', root=ROOT,
                              config={'checkpoint': str(args.checkpoint), 'variant': 'Base'},
                              default_variant='Base')
    document = {'inference_config': inference_config(context, 'trackit.main'),
                'data_root': str(args.data_root.resolve()),
                'phase': args.phase, 'max_tasks': args.max_tasks}
    marker = args.run_root / 'native_protocol.json'
    if marker.exists():
        if json.loads(marker.read_text()) != document:
            raise SystemExit(f'Refusing incompatible Trackit run: {args.run_root}')
    else:
        if args.run_root.exists() and any(args.run_root.iterdir()):
            raise SystemExit(f'Refusing unmarked historical Trackit run: {args.run_root}')
        args.run_root.mkdir(parents=True, exist_ok=True)
        marker.write_text(json.dumps(document, indent=2) + '\n')


if __name__ == '__main__':
    main()
