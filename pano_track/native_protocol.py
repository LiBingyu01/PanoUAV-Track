"""Planar model I/O; circular geometry belongs only to annotation/evaluation."""
import hashlib
import json
import math
from pathlib import Path

from .geometry import split_circular_bbox

PROTOCOL = "source-planar-v1"


def guard_training_run(output, data_root, model, variant):
    """Do not load a circular-trained recovery checkpoint into planar training."""
    import fcntl
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    source_root = Path(__file__).resolve().parents[1]
    sources = ['pano_track/native_protocol.py', 'pano_track/ltr_dataset.py',
               'scripts/run_upstream_ltr_training.py']
    document = {'protocol': PROTOCOL, 'model': model, 'variant': variant,
                'data_root': str(Path(data_root).resolve()),
                'sources': {p: hashlib.sha256((source_root / p).read_bytes()).hexdigest()
                            for p in sources}}
    marker = output / 'native_protocol.json'
    lock_path = output / '.native-protocol.lock'
    with lock_path.open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if marker.exists():
            if json.loads(marker.read_text()) != document:
                raise RuntimeError(f'Refusing incompatible training recovery: {output}')
        else:
            if any(p != lock_path for p in output.iterdir()):
                raise RuntimeError(f'Refusing unmarked historical training directory: {output}')
            marker.write_text(json.dumps(document, indent=2) + '\n')


def envelope(boxes):
    """Ordinary axis-aligned bounding rectangle of planar xywh rectangles."""
    boxes = tuple(tuple(float(v) for v in box) for box in boxes)
    if not boxes:
        raise ValueError("Cannot bound an empty annotation")
    if any(len(b) != 4 or not all(math.isfinite(v) for v in b)
           or b[2] <= 0 or b[3] <= 0 for b in boxes):
        raise ValueError("Invalid planar rectangle")
    left, top = min(b[0] for b in boxes), min(b[1] for b in boxes)
    right, bottom = max(b[0] + b[2] for b in boxes), max(b[1] + b[3] for b in boxes)
    return left, top, right - left, bottom - top


def annotation_box(box, width, height):
    """Convert stored periodic GT to one planar prompt, without moving pixels.

    A split target's planar bounding rectangle spans the image width. This is
    annotation conversion, never a crop, periodic prediction repair or GT reset.
    """
    return envelope(split_circular_bbox(box, width, height))


def frame_annotation_box(frame):
    return envelope(s.xywh for s in frame.segments if s.visible)


def clip_box(box, width, height):
    """Intersect a native prediction with the image, without modulo wrapping."""
    x, y, w, h = map(float, box)
    if not all(math.isfinite(v) for v in (x, y, w, h)) or w <= 0 or h <= 0:
        return None
    left, top = max(0.0, x), max(0.0, y)
    right, bottom = min(float(width), x + w), min(float(height), y + h)
    if right <= left or bottom <= top:
        return None
    return left, top, right - left, bottom - top


def inference_config(context, factory):
    """Bind every model family to its weights, implementation and I/O policy."""
    checkpoint = context.config.get("checkpoint")
    if not checkpoint and context.model.startswith("SAM"):
        relative = ("checkpoints/sam3.1/sam3.1_multiplex.pt" if context.model == "SAM3.1"
                    else "checkpoints/sam2.1_hiera_large.pt")
        checkpoint = Path(context.checkpoints) / relative
    checkpoint = Path(checkpoint).resolve() if checkpoint else None
    stat = checkpoint.stat() if checkpoint else None
    sources = ["pano_track/native_protocol.py", "pano_track/experiment.py",
               "pano_track/model_interfaces.py", "configs/model_interfaces.json", "pano_track/adapters/base.py",
               "pano_track/adapters/models.py", "pano_track/adapters/pytracking_native.py",
               "pano_track/adapters/language_native.py", "pano_track/adapters/sam_native.py"]
    variant = context.config.get("variant") or context.default_variant
    if context.model not in ("SAM2.1", "SAM2Long", "SAM3.1", "DTPTrack"):
        from .adapters.pytracking_native import _SETTINGS
        setting = _SETTINGS[context.model]
        variant = context.config.get("variant") or setting["variant"]
        repo_relative = Path(context.repo).resolve().relative_to(Path(context.root).resolve())
        sources += [str(repo_relative / "lib/test/tracker" / (setting["stem"] + ".py")),
                    str(repo_relative / "experiments" / setting["stem"] / (variant + ".yaml"))]
    if context.model == "DTPTrack":
        sources += ["models/01_visual/DTPTrack/trackit/datasets/SOT/datasets/PanoUAV.py",
                    "models/01_visual/DTPTrack/trackit/data/utils/frame_decode.py"]
    return {
        "protocol": PROTOCOL,
        "coordinate_bridge": PROTOCOL,
        "circular_crop": False,
        "factory": factory,
        "checkpoint": str(checkpoint) if checkpoint else None,
        "checkpoint_bytes": stat.st_size if stat else None,
        "checkpoint_mtime_ns": stat.st_mtime_ns if stat else None,
        "variant": variant,
        "initial_bbox_policy": "planar-envelope-of-visible-initial-GT",
        "prediction_policy": "planar-image-intersection; mask-full-support-AABB",
        "native_dataset": "PanoUAV",
        "source_sha256": {name: hashlib.sha256((Path(context.root) / name).read_bytes()).hexdigest()
                          for name in sources},
    }
