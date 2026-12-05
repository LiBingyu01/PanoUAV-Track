"""Read a single RGB target per sequence in an explicit train/val/test split."""
from dataclasses import dataclass
import json
from pathlib import Path
import re

import numpy as np
from PIL import Image
from .native_protocol import annotation_box


@dataclass
class Sequence:
    name: str
    frames: list
    boxes: np.ndarray
    language: str
    visible: np.ndarray
    width: int
    height: int
    projection: str

    def prompt(self, mode):
        if mode not in ('vision', 'language', 'vl'):
            raise ValueError('mode must be vision, language, or vl')
        result = {'mode': mode}
        if mode in ('vision', 'vl'):
            if not self.visible[0]:
                raise ValueError(f'{self.name}: first frame must contain a visible target')
            result['init_bbox'] = list(annotation_box(self.boxes[0], self.width, self.height))
        if mode in ('language', 'vl'):
            if not self.language.strip():
                raise ValueError(f'{self.name}: language.txt is required for {mode}')
            result['language'] = self.language
        return result


def natural_key(path):
    return [int(s) if s.isdigit() else s.lower() for s in re.split(r'(\d+)', path.name)]


def read_boxes(path):
    rows = []
    for line in Path(path).read_text(encoding='utf-8-sig').splitlines():
        if line.strip():
            rows.append([float(v) for v in re.split(r'[,\s]+', line.strip())])
    boxes = np.asarray(rows, dtype=float)
    if boxes.ndim != 2 or boxes.shape[1] != 4:
        raise ValueError(f'{path}: expected N rows of x,y,w,h (not xyxy or polygons)')
    return boxes


def load_dataset(root, split='test', check_images=False):
    root = Path(root).resolve()
    split_dir = root / split
    names = [s.strip() for s in (split_dir / 'list.txt').read_text().splitlines() if s.strip()]
    if not names or len(names) != len(set(names)):
        raise ValueError('list.txt must contain nonempty unique sequence IDs')
    sequences = []
    for name in names:
        if not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_.-]*', name):
            raise ValueError(f'Unsafe sequence ID: {name!r}')
        folder = split_dir / name
        images = folder / 'img'
        ordered_paths = sorted((p for p in images.iterdir()
                                if p.suffix.lower() in ('.jpg', '.jpeg', '.png') and p.is_file()), key=natural_key)
        frames = [p.resolve() for p in ordered_paths]
        if not frames:
            raise ValueError(f'{name}: empty img directory')
        boxes = read_boxes(folder / 'groundtruth.txt')
        if len(boxes) != len(frames):
            raise ValueError(f'{name}: {len(frames)} frames but {len(boxes)} annotations')
        metadata_path = folder / 'meta.json'
        meta = json.loads(metadata_path.read_text()) if metadata_path.exists() else {}
        projection = meta.get('projection', 'unknown')
        if projection not in ('erp', 'planar', 'unknown'):
            raise ValueError(f'{name}: projection must be erp, planar, or unknown')
        with Image.open(frames[0]) as img:
            width, height = img.size
        if ('width' in meta and meta['width'] != width) or ('height' in meta and meta['height'] != height):
            raise ValueError(f'{name}: meta.json dimensions disagree with first frame')
        if check_images:
            for frame in frames:
                with Image.open(frame) as img:
                    if img.size != (width, height):
                        raise ValueError(f'{name}: changing frame size: {frame}')
                    img.verify()
        visible_path = folder / 'visible.txt'
        if visible_path.exists():
            visibility = np.asarray([float(v) for v in re.split(r'[,\s]+', visible_path.read_text().strip())])
            if len(visibility) != len(frames) or not np.isin(visibility, [0, 1]).all():
                raise ValueError(f'{name}: visible.txt must contain one 0 or 1 per frame')
            visible = visibility.astype(bool)
        else:
            visible = np.ones(len(frames), dtype=bool)
        valid = np.isfinite(boxes).all(axis=1) & (boxes[:, 2:] > 0).all(axis=1)
        if np.any(visible & ~valid):
            raise ValueError(f'{name}: invalid visible boxes; mark absent frames with visible.txt=0')
        if not visible[0]:
            raise ValueError(f'{name}: sequence must start with a visible target for these protocols')
        b = boxes[visible]
        if np.any(b[:, 1] < 0) or np.any(b[:, 1] + b[:, 3] > height + 1e-5):
            raise ValueError(f'{name}: visible box outside vertical image bounds')
        if projection == 'erp':
            if np.any(b[:, 0] < 0) or np.any(b[:, 0] >= width) or np.any(b[:, 2] > width):
                raise ValueError(f'{name}: ERP expects 0<=x<W and 0<w<=W; x+w>W denotes seam crossing')
        elif np.any(b[:, 0] < 0) or np.any(b[:, 0] + b[:, 2] > width + 1e-5):
            raise ValueError(f'{name}: box crosses image boundary; declare ERP if appropriate')
        language_path = folder / 'language.txt'
        if not language_path.exists():
            language_path = folder / 'nlp.txt'
        language = language_path.read_text(encoding='utf-8').strip() if language_path.exists() else ''
        sequences.append(Sequence(name, frames, boxes, language, visible, width, height, projection))
    return sequences


def load_final_tasks(root, split='test', domains=None, sequence_names=None, check_files=False, strict_frame_count=False):
    """Load the reviewed ``data/final`` hierarchy as target-level tasks.

    This explicit entry point keeps the legacy single-target example loader
    backward compatible while making the production data layout unambiguous.
    """

    from .benchmark import iter_final_tasks

    return list(iter_final_tasks(Path(root), split, domains, sequence_names, check_files, strict_frame_count))
