#!/usr/bin/env python3
"""Validate data and export prompt-only inputs plus a separate scoring manifest."""
import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pano_track.data import load_dataset
from pano_track.inputs import UVLTRACK_MODES, ostrack_info, uvltrack_info, sam2_box


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--split', choices=['train', 'val', 'test'], default='test')
    parser.add_argument('--mode', choices=['vision', 'language', 'vl'], required=True)
    parser.add_argument('--out', type=Path, help='New directory; omitted = validation only')
    parser.add_argument('--check-images', action='store_true')
    args = parser.parse_args()
    sequences = load_dataset(args.root, args.split, args.check_images)
    # Validate all prompts before writing any output.
    prompts = [s.prompt(args.mode) for s in sequences]
    if args.out:
        args.out.mkdir(parents=True, exist_ok=False)
        (args.out / 'inputs').mkdir()
        (args.out / 'evaluation').mkdir()
        for seq, prompt in zip(sequences, prompts):
            package = dict(name=seq.name, frames=[str(f) for f in seq.frames],
                           width=seq.width, height=seq.height, projection=seq.projection,
                           prompt=prompt,
                           UVLTrack=dict(TEST_MODE=UVLTRACK_MODES[args.mode],
                                         init_info=uvltrack_info(seq, args.mode)))
            if args.mode == 'vision':
                package['OSTrack'] = {'init_info': ostrack_info(seq)}
                try:
                    package['SAM2.1'] = {'frame_idx': 0, 'obj_id': 1, 'box_xyxy': sam2_box(seq).tolist()}
                except ValueError as exc:
                    package['SAM2.1'] = {'status': 'panorama_adapter_required', 'reason': str(exc)}
            (args.out / 'inputs' / (seq.name + '.json')).write_text(
                json.dumps(package, indent=2, ensure_ascii=False) + '\n')
            gt = dict(boxes=[box.tolist() if visible else None for box, visible in zip(seq.boxes, seq.visible)],
                      visible=seq.visible.tolist())
            (args.out / 'evaluation' / (seq.name + '.json')).write_text(json.dumps(gt, indent=2) + '\n')
    print(f'Validated {len(sequences)} sequences / {sum(len(s.frames) for s in sequences)} frames; mode={args.mode}')


if __name__ == '__main__':
    main()
