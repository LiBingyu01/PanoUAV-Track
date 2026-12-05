"""Map permitted target prompts to upstream APIs; never pass tracking ground truth."""
import numpy as np
from .native_protocol import annotation_box


def ostrack_info(sequence, mode='vision'):
    if mode != 'vision':
        raise ValueError('OSTrack supports vision initialization only')
    return {'init_bbox': list(annotation_box(sequence.prompt(mode)['init_bbox'], sequence.width, sequence.height))}


def uvltrack_info(sequence, mode):
    prompt = sequence.prompt(mode)
    result = {k: v for k, v in prompt.items() if k != 'mode'}
    if 'init_bbox' in result:
        result['init_bbox'] = list(annotation_box(result['init_bbox'], sequence.width, sequence.height))
    return result


UVLTRACK_MODES = {'vision': 'BBOX', 'language': 'NL', 'vl': 'NLBBOX'}


def sam2_box(sequence, mode='vision'):
    if mode != 'vision':
        raise ValueError('SAM 2.1 requires a visual prompt; text needs a separate grounding model')
    x, y, w, h = annotation_box(sequence.prompt(mode)['init_bbox'], sequence.width, sequence.height)
    return np.array([x, y, x + w, y + h], dtype=np.float32)


def sam2_prompt(sequence, mode='vision'):
    return {'box_xyxy': sam2_box(sequence, mode).tolist()}


def mask_to_xywh(mask):
    """All foreground pixels -> one planar half-open bounding rectangle."""
    mask = np.asarray(mask, dtype=bool)
    if mask.ndim != 2:
        raise ValueError('Expected one H x W binary mask for one target ID')
    ys, xs = np.nonzero(mask)
    if not len(xs):
        return [0.0, 0.0, 0.0, 0.0]
    return [float(xs.min()), float(ys.min()),
            float(xs.max() - xs.min() + 1), float(ys.max() - ys.min() + 1)]
