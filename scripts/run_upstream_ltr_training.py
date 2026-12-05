#!/usr/bin/env python3
"""Run an upstream LTR/PyTracking trainer on unmodified PanoUAV images.

This launcher patches only the upstream dataset factory and runtime config.
The model builder, forward pass, native losses, optimizer, trainer and
checkpoint serialization all remain owned by the upstream repository.
"""

from __future__ import annotations

import argparse
import collections
import collections.abc
import hashlib
import importlib
import inspect
import json
import os
from pathlib import Path
import sys
import types
from types import SimpleNamespace
from typing import Any, Dict

import numpy as np

ROOT = Path(__file__).resolve().parents[1]


MODELS: Dict[str, Dict[str, str]] = {
    "ORTrack": {"repo": "models/01_visual/ORTrack", "script": "ortrack", "variant": "deit_tiny_patch16_224"},
    "OSTrack": {"repo": "models/01_visual/OSTrack", "script": "ostrack", "variant": "vitb_256_mae_ce_32x4_ep300"},
    "SGLATrack": {"repo": "models/01_visual/SGLATrack", "script": "sglatrack", "variant": "deit_distilled"},
    "DUTrack": {"repo": "models/03_vision_language/DUTrack", "script": "dutrack", "variant": "dutrack_256_full"},
    "UETrack": {"repo": "models/03_vision_language/UETrack", "script": "uetrack", "variant": "uetrack_base"},
    "UVLTrack": {"repo": "models/03_vision_language/UVLTrack", "script": "uvltrack", "variant": "baseline_base"},
    "JointNLT": {"repo": "models/02_language/JointNLT", "script": "jointnlt", "variant": "swin_b_ep300"},
    "MVLM": {"repo": "models/02_language/MVLM", "script": "mvlm", "variant": "mvlm_TF"},
}


def _ltr_collate_stack1_compat(batch):
    """PyTorch 2.x equivalent of the legacy LTR stack-dimension-1 collate."""

    import torch

    first = batch[0]
    if isinstance(first, torch.Tensor):
        return torch.stack(batch, 1)
    if isinstance(first, np.ndarray):
        return torch.stack([torch.from_numpy(value) for value in batch], 1)
    if isinstance(first, (np.generic, int)):
        return torch.as_tensor(batch, dtype=torch.long if isinstance(first, (int, np.integer)) else None)
    if isinstance(first, float):
        return torch.as_tensor(batch, dtype=torch.double)
    if isinstance(first, (str, bytes)) or first is None:
        return batch
    if isinstance(first, collections.abc.Mapping):
        values = {key: _ltr_collate_stack1_compat([item[key] for item in batch]) for key in first}
        try:
            return type(first)(values)
        except TypeError:
            return values
    if isinstance(first, collections.abc.Sequence):
        values = [_ltr_collate_stack1_compat(items) for items in zip(*batch)]
        try:
            return type(first)(values)
        except TypeError:
            return values
    raise TypeError(f"LTR batch contains unsupported value type: {type(first)}")


def _has(parent: Any, name: str) -> bool:
    if isinstance(parent, dict):
        return name in parent
    return hasattr(parent, name)


def _get(parent: Any, name: str) -> Any:
    return parent[name] if isinstance(parent, dict) else getattr(parent, name)


def _set(parent: Any, name: str, value: Any) -> None:
    if isinstance(parent, dict):
        parent[name] = value
    else:
        setattr(parent, name, value)


def _set_path(root: Any, dotted: str, value: Any, required: bool = False) -> bool:
    target = root
    parts = dotted.split(".")
    for part in parts[:-1]:
        if not _has(target, part):
            if required:
                raise KeyError(f"Config has no {dotted}")
            return False
        target = _get(target, part)
    if not _has(target, parts[-1]) and required:
        raise KeyError(f"Config has no {dotted}")
    if not _has(target, parts[-1]):
        return False
    _set(target, parts[-1], value)
    return True


def _dependency_overrides(model: str, cfg: Any) -> None:
    checkpoint_root = ROOT / "checkpoints" / model
    paths = {
        # These two upstream builders infer "full tracker" versus "backbone"
        # from the path string. Use the shared path so the model directory name
        # does not accidentally trigger the full-tracker branch.
        "ORTrack": [("MODEL.PRETRAIN_FILE", ROOT / "checkpoints/shared/deit/deit_tiny_patch16_224-a1311bcf.pth")],
        "OSTrack": [("MODEL.PRETRAIN_FILE", ROOT / "checkpoints/shared/mae/mae_pretrain_vit_base.pth")],
        "SGLATrack": [("MODEL.PRETRAIN_FILE", checkpoint_root / "pretrained_models/deit_tiny_distilled_patch16_224.pth")],
        "DUTrack": [
            ("MODEL.PRETRAIN_FILE", ROOT / "checkpoints/shared/itpn/fast_itpn_base_clipl_e1600.pt"),
            ("MODEL.BACKBONE.BERT_DIR", checkpoint_root / "pretrained_models/bert-base-cased"),
            ("MODEL.BACKBONE.BLIP_DIR", checkpoint_root / "pretrained_models/blip-image-captioning-base"),
        ],
        "UETrack": [
            ("TRAIN.TEACHER_PATH", checkpoint_root / "pretrained_models/sutrack_b/SUTRACK_ep0300.pth.tar"),
            ("MODEL.ENCODER.PRETRAIN_TYPE", checkpoint_root / "pretrained_models/fast_itpn_tiny_1600e_1k.pt"),
            ("MODEL.TEXT_ENCODER.TYPE", checkpoint_root / "pretrained_models/ViT-L-14.pt"),
        ],
        "UVLTrack": [
            ("MODEL.BACKBONE.PRETRAINED_PATH", checkpoint_root / "pretrain/mae_pretrain_vit_base.pth"),
            ("MODEL.BACKBONE.LANGUAGE.TYPE", checkpoint_root / "pretrain/bert"),
            ("MODEL.BACKBONE.LANGUAGE.VOCAB_PATH", checkpoint_root / "pretrain/bert/vocab.txt"),
        ],
        "JointNLT": [
            ("MODEL.LANGUAGE.PATH", checkpoint_root / "pretrained/bert"),
            ("MODEL.LANGUAGE.VOCAB_PATH", checkpoint_root / "pretrained/bert/vocab.txt"),
        ],
        "MVLM": [
            ("MODEL.ENCODER.PRETRAIN_TYPE", checkpoint_root / "pretrained/itpn/fast_itpn_base_clipl_e1600.pt"),
            ("MODEL.TEXT_ENCODER.TYPE", checkpoint_root / "pretrained/clip/ViT-L-14.pt"),
        ],
    }
    for dotted, path in paths.get(model, []):
        if not path.exists():
            raise FileNotFoundError(f"Missing {model} initialization dependency: {path}")
        _set_path(cfg, dotted, str(path), required=True)
    if model == "MVLM":
        # A complete MVLM tracker would violate the encoder-only protocol.
        _set_path(cfg, "MODEL.PRETRAINED_MODEL", None, required=True)
        _set_path(cfg, "TRAIN.PRETRAINED_PATH", None, required=True)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _initialization_audit(model: str, cfg: Any) -> Dict[str, Any]:
    checkpoint_root = ROOT / "checkpoints" / model
    sources = {
        "JointNLT": {
            "visual_encoder": checkpoint_root / "pretrained/swin_base_patch4_window7_224_22k.pth",
            "language_encoder": checkpoint_root / "pretrained/bert/pytorch_model.bin",
            "language_config": checkpoint_root / "pretrained/bert/config.json",
            "language_vocab": checkpoint_root / "pretrained/bert/vocab.txt",
        },
        "MVLM": {
            "visual_encoder": checkpoint_root / "pretrained/itpn/fast_itpn_base_clipl_e1600.pt",
            "language_encoder": checkpoint_root / "pretrained/clip/ViT-L-14.pt",
        },
    }.get(model)
    if sources is None:
        return {}

    forbidden_root = (ROOT / "checkpoints_pretrained").resolve()
    artifacts = {}
    for role, path in sources.items():
        if not path.is_file():
            raise FileNotFoundError(f"Missing {model} generic initialization artifact: {path}")
        resolved = path.resolve()
        if resolved == forbidden_root or forbidden_root in resolved.parents:
            raise ValueError(f"Task-trained checkpoint is forbidden for from-scratch training: {resolved}")
        artifacts[role] = {
            "path": str(resolved),
            "sha256": _sha256(resolved),
            "bytes": resolved.stat().st_size,
        }

    if model == "MVLM":
        for dotted in ("MODEL.PRETRAINED_MODEL", "TRAIN.PRETRAINED_PATH"):
            target = cfg
            for part in dotted.split("."):
                target = _get(target, part)
            if target is not None:
                raise ValueError(f"{dotted} must stay null, got {target!r}")
    return {
        "model": model,
        "policy": "generic_encoder_initialization_only",
        "tracker_weights_loaded": False,
        "forbidden_root": str(forbidden_root),
        "artifacts": artifacts,
    }


def _scale_epoch(value: int, original_epochs: int, epochs: int) -> int:
    return max(1, min(epochs - 1, round(value * epochs / original_epochs)))


def _override_config(cfg: Any, args: argparse.Namespace) -> Dict[str, Any]:
    train_cfg = _get(cfg, "TRAIN")
    original_epochs = int(_get(train_cfg, "EPOCH"))
    schedule: Dict[str, Any] = {
        "model": args.model,
        "original_epochs": original_epochs,
        "epochs": args.epochs,
        "checkpoint_interval": args.checkpoint_interval,
        "checkpoint_selection": "top_3_proxy_candidates_then_full_val_then_best_test",
        "optimization": {
            "optimizer": str(_get(train_cfg, "OPTIMIZER")),
            "base_lr": float(_get(train_cfg, "LR")),
            "weight_decay": float(_get(train_cfg, "WEIGHT_DECAY")),
        },
    }
    for key in ("BACKBONE_MULTIPLIER", "ENCODER_MULTIPLIER"):
        if _has(train_cfg, key):
            schedule["optimization"][key.lower()] = float(_get(train_cfg, key))
    _set_path(cfg, "DATA.TRAIN.DATASETS_NAME", ["PANOUAV_TRAIN"], required=True)
    _set_path(cfg, "DATA.TRAIN.DATASETS_RATIO", [1], required=True)
    _set_path(cfg, "DATA.TRAIN.SAMPLE_PER_EPOCH", args.samples_per_epoch, required=True)
    for group in ("VAL", "VALTRACK", "VALVL"):
        _set_path(cfg, f"DATA.{group}.DATASETS_NAME", ["PANOUAV_VAL"])
        _set_path(cfg, f"DATA.{group}.DATASETS_RATIO", [1])
        _set_path(cfg, f"DATA.{group}.SAMPLE_PER_EPOCH", args.val_samples)
    _set_path(cfg, "TRAIN.EPOCH", args.epochs, required=True)
    _set_path(cfg, "TEST.EPOCH", args.epochs)
    _set_path(cfg, "TRAIN.BATCH_SIZE", args.batch_size, required=True)
    _set_path(cfg, "TRAIN.NUM_WORKER", args.workers, required=True)
    # Checkpoint selection is performed by the common validation runner.
    # Some released actors (notably SGLATrack) request train-only tensors from
    # an eval forward, so their legacy in-trainer validation is not portable.
    _set_path(cfg, "TRAIN.VAL_EPOCH_INTERVAL", args.epochs + 1)
    if _has(_get(cfg, "TRAIN"), "LR_DROP_EPOCH"):
        original_drop = int(_get(_get(cfg, "TRAIN"), "LR_DROP_EPOCH"))
        scaled_drop = _scale_epoch(original_drop, original_epochs, args.epochs)
        _set_path(cfg, "TRAIN.LR_DROP_EPOCH", scaled_drop, required=True)
        schedule["lr_drop_epoch"] = {
            "original": original_drop,
            "effective": scaled_drop,
        }
    scheduler = _get(_get(cfg, "TRAIN"), "SCHEDULER")
    schedule["scheduler"] = str(_get(scheduler, "TYPE"))
    if _has(scheduler, "WARM_EPOCH"):
        original_warmup = int(_get(scheduler, "WARM_EPOCH"))
        scaled_warmup = max(1, round(original_warmup * args.epochs / original_epochs))
        _set(scheduler, "WARM_EPOCH", scaled_warmup)
        schedule["scheduler_warmup_epoch"] = {
            "original": original_warmup,
            "effective": scaled_warmup,
            "source": "scaled_from_upstream_schedule",
        }
    elif args.model == "MVLM":
        # MVLM's released 60-epoch step schedule has no warmup. Use the same
        # 10%-of-training linear warmup policy as the rescaled JointNLT run,
        # then retain MVLM's original 90%-of-training decay location.
        warmup_epochs = max(1, round(args.epochs * 0.10))
        _set(scheduler, "WARM_EPOCH", warmup_epochs)
        schedule["scheduler"] = "step_with_linear_warmup"
        schedule["scheduler_warmup_epoch"] = {
            "original": 0,
            "effective": warmup_epochs,
            "source": "common_10_percent_fair_training_policy",
        }
    if _has(scheduler, "MILESTONES"):
        original_milestones = [int(value) for value in _get(scheduler, "MILESTONES")]
        scaled_milestones = [
            _scale_epoch(value, original_epochs, args.epochs)
            for value in original_milestones
        ]
        _set(scheduler, "MILESTONES", scaled_milestones)
        schedule["scheduler_milestones"] = {
            "original": original_milestones,
            "effective": scaled_milestones,
        }
    if args.model in {"OSTrack", "ORTrack", "SGLATrack"}:
        original_start = int(_get(_get(cfg, "TRAIN"), "CE_START_EPOCH"))
        original_warm = int(_get(_get(cfg, "TRAIN"), "CE_WARM_EPOCH"))
        scaled_start = _scale_epoch(original_start, original_epochs, args.epochs)
        scaled_warm = max(1, round(original_warm * args.epochs / original_epochs))
        _set_path(cfg, "TRAIN.CE_START_EPOCH", scaled_start, required=True)
        _set_path(cfg, "TRAIN.CE_WARM_EPOCH", scaled_warm, required=True)
        schedule["candidate_elimination"] = {
            "start_epoch": scaled_start,
            "warmup_epochs": scaled_warm,
            "source": "scaled_from_selected_300_epoch_config",
        }
    elif args.model == "DUTrack":
        # DUTrack's 45-epoch YAML inherits 20/80 from the 300-epoch OSTrack
        # defaults. Treat those as the source schedule instead of scaling the
        # already-stale 80-epoch warmup against a 45-epoch run.
        _set_path(cfg, "TRAIN.CE_START_EPOCH", 7, required=True)
        _set_path(cfg, "TRAIN.CE_WARM_EPOCH", 27, required=True)
        schedule["candidate_elimination"] = {
            "start_epoch": 7,
            "warmup_epochs": 27,
            "source": "normalized_from_upstream_20_80_over_300_epoch_defaults",
        }
    if args.model == "UETrack":
        task_index = _get(_get(cfg, "MODEL"), "TASK_INDEX")
        language_index = _get(task_index, "TNL2K")
        _set(task_index, "PANOUAV_TRAIN", language_index)
        _set(task_index, "PANOUAV_VAL", language_index)
    _dependency_overrides(args.model, cfg)
    schedule["initialization"] = _initialization_audit(args.model, cfg)
    return schedule


def patch_trainer(trainer_class, epochs: int, interval: int) -> None:
    """Keep native optimization, propagate failures, and set checkpoint cadence."""
    original_init = trainer_class.__init__
    original_save = trainer_class.save_checkpoint
    original_train = trainer_class.train
    signature = inspect.signature(original_init)

    def initialize(self, *positional, **keyword):
        bound = signature.bind(self, *positional, **keyword)
        bound.arguments["settings"].save_every_epoch = True
        return original_init(*bound.args, **bound.kwargs)

    def save(self, *positional, **keyword):
        if self.epoch % interval == 0 or self.epoch == epochs:
            return original_save(self, *positional, **keyword)

    def train(self, *positional, **keyword):
        bound = inspect.signature(original_train).bind(self, *positional, **keyword)
        bound.arguments["fail_safe"] = False
        return original_train(*bound.args, **bound.kwargs)

    trainer_class.__init__ = initialize
    trainer_class.save_checkpoint = save
    trainer_class.train = train


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=sorted(MODELS), required=True)
    parser.add_argument("--data-root", type=Path, default=ROOT / "data/final")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--variant")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument(
        "--checkpoint-interval", "--validation-interval",
        dest="checkpoint_interval", type=int, default=5,
        help="Checkpoint cadence; --validation-interval is a compatibility alias",
    )
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--samples-per-epoch", type=int, default=60000)
    parser.add_argument("--val-samples", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--check-batch", action="store_true", help="Build native dataloaders and read one train batch")
    args = parser.parse_args()
    if min(args.epochs, args.checkpoint_interval, args.batch_size, args.samples_per_epoch, args.val_samples) <= 0 or args.workers < 0:
        parser.error("epochs, batch size and sample counts must be positive; workers must be non-negative")

    spec = MODELS[args.model]
    repo = (ROOT / spec["repo"]).resolve()
    data_root = args.data_root.resolve()
    output = args.output.resolve()
    if not repo.is_dir():
        raise FileNotFoundError(repo)
    if not data_root.is_dir():
        raise FileNotFoundError(data_root)
    sys.path.insert(0, str(ROOT))
    from pano_track.native_protocol import guard_training_run
    guard_training_run(output, data_root, args.model, args.variant or spec["variant"])

    sys.path.insert(0, str(repo))
    sys.path.insert(0, str(repo / "lib/train"))
    sys.path.insert(0, str(repo / "tracking"))
    os.chdir(repo)

    import torch

    if args.model == "UVLTrack":
        # UVLTrack predates NumPy 1.24 and uses the removed scalar aliases in
        # its MAE position embedding and native tracker utilities.
        for alias, value in (("float", float), ("int", int), ("bool", bool)):
            if alias not in np.__dict__:
                setattr(np, alias, value)

    # PyTorch 1.x exposed these aliases to DataLoader implementations. The
    # upstream papers still import them, while PyTorch 2.x removed the module.
    if "torch._six" not in sys.modules:
        torch_six = types.ModuleType("torch._six")
        torch_six.string_classes = (str, bytes)
        torch_six.int_classes = (int,)
        sys.modules["torch._six"] = torch_six
    for legacy_name in ("Mapping", "Sequence", "Iterable", "MutableMapping"):
        if not hasattr(collections, legacy_name):
            setattr(collections, legacy_name, getattr(collections.abc, legacy_name))
    if args.model == "UETrack" and "lib.train.admin.local" not in sys.modules:
        # These trusted upstream snapshots contain an EnvironmentSettings
        # object from the author's generated local.py. That module is not
        # versioned upstream; only its attribute dictionary is needed while
        # unpickling the checkpoint.
        legacy_local = types.ModuleType("lib.train.admin.local")

        class EnvironmentSettings:
            pass

        EnvironmentSettings.__module__ = legacy_local.__name__
        legacy_local.EnvironmentSettings = EnvironmentSettings
        sys.modules[legacy_local.__name__] = legacy_local
    script_name = spec["script"]
    variant = args.variant or spec["variant"]

    config_module = importlib.import_module(f"lib.config.{script_name}.config")
    torch.backends.cudnn.benchmark = True
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.set_float32_matmul_precision("high")
    original_update = config_module.update_config_from_file

    def update_with_panouav(path: str) -> None:
        original_update(path)
        schedule = _override_config(config_module.cfg, args)
        if int(os.environ.get("RANK", "0")) == 0:
            (output / "training_schedule.json").write_text(
                json.dumps(schedule, indent=2, sort_keys=True) + "\n"
            )

    config_module.update_config_from_file = update_with_panouav

    base_functions = importlib.import_module("lib.train.base_functions")
    if args.model == "JointNLT":
        # The released builder stores the Swin source in a module-level URL.
        # Point it at the verified generic ImageNet-22K encoder checkpoint.
        swin_module = importlib.import_module("lib.models.visual_model.swin_transformer")
        swin_name = "swin_base_patch4_window7_224_in22k"
        swin_path = ROOT / "checkpoints/JointNLT/pretrained/swin_base_patch4_window7_224_22k.pth"
        if not swin_path.is_file():
            raise FileNotFoundError(swin_path)
        resolved_swin_path = swin_path.resolve()
        swin_module._cfg[swin_name]["url"] = str(resolved_swin_path)
        original_swin_init = swin_module.SwinTransformer.init_weights

        def init_swin_from_local_file(self, pretrained=None):
            if pretrained != str(resolved_swin_path):
                return original_swin_init(self, pretrained)
            # Initialize newly introduced tracker-side parameters exactly as
            # upstream does, then overlay the task-agnostic Swin encoder.
            original_swin_init(self, None)
            checkpoint = torch.load(resolved_swin_path, map_location="cpu", weights_only=False)
            state_dict = checkpoint["model"]
            swin_module._update_state_dict_(state_dict)
            self.load_state_dict(state_dict, strict=False)

        swin_module.SwinTransformer.init_weights = init_swin_from_local_file
    if args.model == "MVLM":
        # Preserve MVLM's paper step schedule while adding the requested
        # epoch-level linear warmup. LambdaLR keeps the decay at the globally
        # scaled LR_DROP_EPOCH instead of delaying it by the warmup duration.
        original_optimizer_scheduler = base_functions.get_optimizer_scheduler

        def optimizer_scheduler_with_warmup(net, cfg):
            optimizer, _ = original_optimizer_scheduler(net, cfg)
            warmup_epochs = int(cfg.TRAIN.SCHEDULER.WARM_EPOCH)
            drop_epoch = int(cfg.TRAIN.LR_DROP_EPOCH)
            gamma = float(cfg.TRAIN.SCHEDULER.DECAY_RATE)

            def lr_factor(epoch):
                if epoch < warmup_epochs:
                    alpha = (epoch + 1) / warmup_epochs
                    return 0.01 * (1.0 - alpha) + alpha
                return gamma if epoch >= drop_epoch else 1.0

            return optimizer, torch.optim.lr_scheduler.LambdaLR(optimizer, lr_factor)

        base_functions.get_optimizer_scheduler = optimizer_scheduler_with_warmup
    loader_module = importlib.import_module("lib.train.data.loader")
    if "out.resize_(0)" in inspect.getsource(loader_module.ltr_collate_stack1):
        loader_module.ltr_collate_stack1 = _ltr_collate_stack1_compat

    def accelerated_loader_init(
        self, name, dataset, training=True, batch_size=1, shuffle=False, sampler=None,
        batch_sampler=None, num_workers=0, epoch_interval=1, collate_fn=None,
        stack_dim=0, pin_memory=False, drop_last=False, timeout=0, worker_init_fn=None,
    ):
        if collate_fn is None:
            if stack_dim == 0:
                collate_fn = loader_module.ltr_collate
            elif stack_dim == 1:
                collate_fn = loader_module.ltr_collate_stack1
            else:
                raise ValueError("stack_dim must be 0 or 1")
        loader_kwargs = {}
        if num_workers > 0:
            loader_kwargs.update(persistent_workers=True, prefetch_factor=4)
        torch.utils.data.DataLoader.__init__(
            self,
            dataset=dataset,
            batch_size=batch_size,
            shuffle=shuffle,
            sampler=sampler,
            batch_sampler=batch_sampler,
            num_workers=num_workers,
            collate_fn=collate_fn,
            pin_memory=torch.cuda.is_available() or pin_memory,
            drop_last=drop_last,
            timeout=timeout,
            worker_init_fn=worker_init_fn,
            **loader_kwargs,
        )
        self.name = name
        self.training = training
        self.epoch_interval = epoch_interval
        self.stack_dim = stack_dim

    loader_module.LTRLoader.__init__ = accelerated_loader_init
    from pano_track.ltr_dataset import PanoUAVLTRDataset

    def pano_datasets(names, settings, image_loader):
        result = []
        for name in names:
            if name not in ("PANOUAV_TRAIN", "PANOUAV_VAL"):
                raise ValueError(f"Runtime config requested unexpected dataset {name!r}")
            split = "train" if name.endswith("TRAIN") else "val"
            result.append(PanoUAVLTRDataset(
                data_root,
                split,
                image_loader,
                frame_language_description=args.model == "DUTrack",
            ))
        return result

    base_functions.names2datasets = pano_datasets
    if args.model == "JointNLT":
        processing_module = importlib.import_module("lib.train.data.processing")
        original_template_paths = processing_module.TemplateProcessing._get_templates_and_anno

        def templates_from_collated_paths(self, grounding_path, grounding_dict, grounding_image_coords):
            normalized = [tuple(item) if isinstance(item, list) else item for item in grounding_path]
            if normalized and all(isinstance(item, str) for item in normalized):
                normalized = [tuple(normalized)]
            return original_template_paths(self, normalized, grounding_dict, grounding_image_coords)

        processing_module.TemplateProcessing._get_templates_and_anno = templates_from_collated_paths
    if args.model == "UVLTrack":
        # UVLTrack always constructs three legacy validation loaders. Their
        # disabled epoch intervals leave None entries in the released trainer's
        # stats dictionary. Validation/checkpoint selection is handled by the
        # common evaluator, so expose only the native train loader.
        original_build_dataloaders = base_functions.build_dataloaders

        def build_train_dataloader_only(cfg, settings):
            return original_build_dataloaders(cfg, settings)[:1]

        base_functions.build_dataloaders = build_train_dataloader_only
    if args.model == "UETrack":
        # UETrack's released train configuration and teacher both consume six
        # visual channels. Its native test tracker handles RGB-only datasets by
        # copying RGB into the absent second modality; apply the same input
        # adaptation to native training batches.
        actor_module = importlib.import_module("lib.train.actors.uetrack")
        original_forward_pass = actor_module.UETrack_Actor.forward_pass

        def forward_pass_with_rgb_copy(self, data):
            for key in ("template_images", "search_images"):
                value = data[key]
                if value.ndim == 5 and value.shape[2] == 3:
                    data[key] = torch.cat((value, value), dim=2)
            return original_forward_pass(self, data)

        actor_module.UETrack_Actor.forward_pass = forward_pass_with_rgb_copy
    if args.model == "MVLM":
        # The released tracker duplicates RGB into its absent second visual
        # modality at inference. Its training actor omitted that adaptation
        # even though Fast-iTPN is fixed to six input channels.
        actor_module = importlib.import_module("lib.train.actors.mvlm")
        original_forward_pass = actor_module.MVLM_Actor.forward_pass

        def forward_pass_with_rgb_copy(self, data):
            if self.cfg.DATA.MULTI_MODAL_VISION:
                for key in ("template_images", "search_images"):
                    value = data[key]
                    if value.ndim == 5 and value.shape[2] == 3:
                        data[key] = torch.cat((value, value), dim=2)
            return original_forward_pass(self, data)

        actor_module.MVLM_Actor.forward_pass = forward_pass_with_rgb_copy
    if args.model == "DUTrack":
        # The released stage-two builder expects a complete tracker under
        # checkpoint['net']. Initialize its visual encoder from the generic
        # Fast-iTPN instead; the tracking and language fusion layers stay new.
        dutrack_module = importlib.import_module("lib.models.dutrack.dutrack")
        original_backbone = dutrack_module.fast_itpn_base_3324_patch16_224

        def backbone_from_generic_weights(pretrained=False, **keyword):
            from pano_track.initialization import LegacyPaddingTokenizer, load_generic_backbone
            backbone = original_backbone(pretrained=False, **keyword)
            backbone.tokenizer = LegacyPaddingTokenizer(backbone.tokenizer)
            if pretrained:
                report = load_generic_backbone(backbone, Path(pretrained))
                if int(os.environ.get("RANK", "0")) == 0:
                    (output / "backbone_initialization.json").write_text(
                        json.dumps(report, indent=2) + "\n"
                    )
            return backbone

        dutrack_module.fast_itpn_base_3324_patch16_224 = backbone_from_generic_weights
    trainers = importlib.import_module("lib.train.trainers")
    trainer_class = trainers.LTRTrainer_adapt if args.model == "UETrack" else trainers.LTRTrainer
    patch_trainer(trainer_class, args.epochs, args.checkpoint_interval)
    from pano_track.checkpoint_proxy import patch_epoch_proxy
    patch_epoch_proxy(trainer_class, output / "epoch_proxy.json")
    admin_settings = importlib.import_module("lib.train.admin.settings")

    def runtime_environment():
        return SimpleNamespace(
            workspace_dir=str(output),
            tensorboard_dir=str(output / "tensorboard"),
            pretrained_networks=str(output / "pretrained_networks"),
        )

    admin_settings.env_settings = runtime_environment
    yaml_path = repo / "experiments" / script_name / f"{variant}.yaml"
    if not yaml_path.is_file():
        raise FileNotFoundError(yaml_path)

    if args.dry_run:
        update_with_panouav(str(yaml_path))
        train_data = pano_datasets(["PANOUAV_TRAIN"], None, lambda path: np.zeros((1, 1, 3), dtype=np.uint8))
        report = {
            "model": args.model,
            "repo": str(repo),
            "variant": variant,
            "data_root": str(data_root),
            "train_tasks": len(train_data[0]),
            "epochs": args.epochs,
            "checkpoint_interval": args.checkpoint_interval,
            "samples_per_epoch": args.samples_per_epoch,
        }
        if args.check_batch:
            settings = admin_settings.Settings()
            settings.script_name = script_name
            settings.config_name = variant
            settings.local_rank = -1
            settings.save_dir = str(output)
            settings.use_lmdb = False
            settings.use_wandb = False
            base_functions.update_settings(settings, config_module.cfg)
            loaders = base_functions.build_dataloaders(config_module.cfg, settings)
            if not isinstance(loaders, (tuple, list)):
                loaders = (loaders,)
            train_loader = loaders[0]
            batch = next(iter(train_loader))
            report["batch_keys"] = sorted(batch.keys())
            template_key = "template_images" if "template_images" in batch else "grounding_images"
            report["template_key"] = template_key
            report["template_shape"] = list(batch[template_key].shape)
            report["search_shape"] = list(batch["search_images"].shape)
        print(report)
        return

    import torch.distributed as dist

    # These are explicitly selected, trusted upstream checkpoints. PyTorch
    # 2.6 changed torch.load() to weights_only=True by default, but the older
    # LTR trainers also serialize their AverageMeter training state.
    original_torch_load = torch.load

    def trusted_checkpoint_load(*load_args, **load_kwargs):
        load_kwargs.setdefault("weights_only", False)
        return original_torch_load(*load_args, **load_kwargs)

    torch.load = trusted_checkpoint_load

    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0")) if world_size > 1 else -1
    if world_size > 1:
        dist.init_process_group(backend="nccl")
        torch.cuda.set_device(local_rank)
    else:
        torch.cuda.set_device(0)
    run_module = importlib.import_module("lib.train.run_training")
    try:
        run_module.run_training(
            script_name,
            variant,
            cudnn_benchmark=True,
            local_rank=local_rank,
            save_dir=str(output),
            base_seed=args.seed,
        )
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


if __name__ == "__main__":
    main()
