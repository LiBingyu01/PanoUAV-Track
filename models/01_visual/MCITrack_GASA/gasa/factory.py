"""Build the unchanged MCITrack network with a GASA search wrapper."""
from copy import deepcopy
from pathlib import Path
import collections
import collections.abc
import sys
import types
from types import SimpleNamespace
from .settings import GASAConfig

REPO = Path(__file__).resolve().parents[1]
ROOT = REPO.parents[2]
DEFAULT_CHECKPOINT = ROOT / 'checkpoints_pretrained/MCITrack/MCITRACK_ep0300.pth.tar'
DEFAULT_VARIANT = 'mcitrack_b224'


def compatibility():
    if 'lib' in sys.modules and REPO not in Path(sys.modules['lib'].__file__).resolve().parents:
        raise RuntimeError('Run each tracker in a separate Python process')
    sys.path.insert(0, str(REPO))
    import torch
    local_name = 'lib.train.admin.local'
    if local_name not in sys.modules and not (REPO / 'lib/train/admin/local.py').is_file():
        module = types.ModuleType(local_name)
        settings = type('EnvironmentSettings', (), {})
        settings.__module__ = local_name
        module.EnvironmentSettings = settings
        sys.modules[local_name] = module
    if not getattr(torch.load, '_panouav_legacy_default', False):
        original = torch.load
        def legacy_load(*args, **kwargs):
            kwargs.setdefault('weights_only', False)
            return original(*args, **kwargs)
        legacy_load._panouav_legacy_default = True
        torch.load = legacy_load
    if 'torch._six' not in sys.modules:
        six = types.ModuleType('torch._six')
        six.string_classes, six.int_classes = (str, bytes), (int,)
        sys.modules['torch._six'] = six
    for name in ('Mapping', 'Sequence', 'Iterable', 'MutableMapping'):
        if not hasattr(collections, name):
            setattr(collections, name, getattr(collections.abc, name))


def build_tracker(config=None, checkpoint=DEFAULT_CHECKPOINT, variant=DEFAULT_VARIANT, device='cuda'):
    compatibility()
    import torch
    if device != "cuda":
        raise ValueError("The native tracker requires CUDA")
    if not Path(checkpoint).is_file():
        raise FileNotFoundError(checkpoint)
    torch.manual_seed(0)
    from lib.config.mcitrack.config import cfg, update_config_from_file
    update_config_from_file(str(REPO / 'experiments/mcitrack' / f'{variant}.yaml'))
    settings = deepcopy(cfg)
    params = SimpleNamespace(cfg=settings, checkpoint=str(checkpoint), device=device,
        gasa=config or GASAConfig(), template_factor=settings.TEST.TEMPLATE_FACTOR,
        template_size=settings.TEST.TEMPLATE_SIZE, search_factor=settings.TEST.SEARCH_FACTOR,
        search_size=settings.TEST.SEARCH_SIZE, save_all_boxes=False, debug=0,
        yaml_name=variant)
    from lib.test.tracker.mcitrack_gasa import MCITRACKGASA
    from lib.models.mcitrack import encoder
    original_is_main = encoder.is_main_process
    encoder.is_main_process = lambda: False
    try:
        return MCITRACKGASA(params, 'PanoUAV')
    finally:
        encoder.is_main_process = original_is_main
