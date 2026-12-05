"""Build the copied native PUTrack, with a strict checkpoint and explicit options."""
from pathlib import Path
import sys
import types
from types import SimpleNamespace
from .settings import PUTrackConfig

REPO = Path(__file__).resolve().parents[1]
ROOT = REPO.parents[2]
DEFAULT_CHECKPOINT = ROOT / 'checkpoints_pretrained/OSTrack/OSTrack_ep0300.pth.tar'
DEFAULT_VARIANT = 'vitb_256_mae_ce_32x4_ep300'


def compatibility():
    if 'lib' in sys.modules:
        path = Path(sys.modules['lib'].__file__).resolve()
        if REPO not in path.parents:
            raise RuntimeError(f'Another tracker lib is already imported: {path}. Use a separate process.')
    sys.path.insert(0, str(REPO))
    if 'torch._six' not in sys.modules:
        shim = types.ModuleType('torch._six')
        shim.string_classes, shim.int_classes = (str, bytes), (int,)
        sys.modules['torch._six'] = shim
    name = 'lib.train.admin.local'
    if name not in sys.modules and not (REPO/'lib/train/admin/local.py').exists():
        shim = types.ModuleType(name)
        cls = type('EnvironmentSettings', (), {})
        cls.__module__ = name
        shim.EnvironmentSettings = cls
        sys.modules[name] = shim


def build_tracker(config=None, checkpoint=DEFAULT_CHECKPOINT, variant=DEFAULT_VARIANT, device='cuda'):
    compatibility()
    from copy import deepcopy
    import torch
    from lib.config.putrack.config import cfg, update_config_from_file
    from lib.test.tracker.putrack import PUTrack
    if not Path(checkpoint).is_file():
        raise FileNotFoundError(checkpoint)
    torch.manual_seed(0)
    update_config_from_file(str(REPO / 'experiments/putrack' / f'{variant}.yaml'))
    settings = deepcopy(cfg)
    params = SimpleNamespace(cfg=settings, checkpoint=str(checkpoint), device=device,
        putrack=config or PUTrackConfig(), template_factor=settings.TEST.TEMPLATE_FACTOR,
        template_size=settings.TEST.TEMPLATE_SIZE, search_factor=settings.TEST.SEARCH_FACTOR,
        search_size=settings.TEST.SEARCH_SIZE, save_all_boxes=False, debug=0)
    return PUTrack(params)
