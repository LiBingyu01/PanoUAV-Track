"""Native factory for the PyTracking-style repositories in this workspace.

This module does not alter an upstream architecture. It loads the repository's
own YAML/config builder, tracker class, and an explicitly supplied final
checkpoint. Run each model in its own Python process/environment because the
upstream repositories all own a top-level package named ``lib``.
"""

from __future__ import annotations

import importlib
import inspect
import os
import collections
import collections.abc
from pathlib import Path
from types import SimpleNamespace
import sys
import types
from typing import Any, Dict

from .base import AdapterConfigurationError, AdapterContext
from ..model_interfaces import get_model_spec


_SETTINGS: Dict[str, Dict[str, Any]] = {
    "ORTrack": {"stem": "ortrack", "variant": "deit_tiny_patch16_224", "dataset": True},
    "OSTrack": {"stem": "ostrack", "variant": "vitb_256_mae_ce_32x4_ep300", "dataset": True},
    "SGLATrack": {"stem": "sglatrack", "variant": "deit_distilled", "dataset": True},
    "LETrack": {"stem": "letrack", "variant": "baseline_WOCE", "dataset": True},
    "ODTrack": {"stem": "odtrack", "variant": "baseline", "dataset": False},
    "MCITrack": {"stem": "mcitrack", "variant": "mcitrack_b224", "dataset": True},
    "MambaLCT": {"stem": "mambalct", "variant": "baseline_256", "dataset": False},
    "JointNLT": {"stem": "jointnlt", "variant": "swin_b_ep300", "dataset": True},
    "MVLM": {"stem": "mvlm", "variant": "mvlm_TF", "dataset": True},
    "DUTrack": {"stem": "dutrack", "variant": "dutrack_256_full", "dataset": False},
    "UETrack": {"stem": "uetrack", "variant": "uetrack_base", "dataset": True},
    "UVLTrack": {"stem": "uvltrack", "variant": "baseline_base", "dataset": True},
}


def _set_nested(root: Any, dotted: str, value: Any) -> None:
    target = root
    parts = dotted.split(".")
    for part in parts[:-1]:
        target = target[part] if isinstance(target, dict) else getattr(target, part)
    if isinstance(target, dict):
        target[parts[-1]] = value
    else:
        setattr(target, parts[-1], value)


def _checkpoint(context: AdapterContext) -> Path:
    raw = context.config.get("checkpoint")
    if not raw:
        raise AdapterConfigurationError(
            f"{context.model} requires --checkpoint pointing to a final tracker checkpoint. "
            "The manifest's backbone/pretraining dependency is not a trained PanoUAV model."
        )
    path = Path(raw).resolve()
    if not path.is_file():
        raise AdapterConfigurationError(f"Missing final tracker checkpoint: {path}")
    if path.name.endswith(".part") or ".part" in path.name:
        raise AdapterConfigurationError(f"Refusing partial checkpoint: {path}")
    return path


def _patch_dependency_paths(model: str, cfg: Any, context: AdapterContext) -> None:
    checkpoints = Path(context.checkpoints)
    if model == "JointNLT":
        _set_nested(cfg, "MODEL.LANGUAGE.PATH", str(checkpoints / "pretrained/bert"))
        _set_nested(cfg, "MODEL.LANGUAGE.VOCAB_PATH", str(checkpoints / "pretrained/bert/vocab.txt"))
    elif model == "MVLM":
        _set_nested(cfg, "MODEL.ENCODER.PRETRAIN_TYPE", str(checkpoints / "pretrained/itpn/fast_itpn_base_clipl_e1600.pt"))
        _set_nested(cfg, "MODEL.TEXT_ENCODER.TYPE", str(checkpoints / "pretrained/clip/ViT-L-14.pt"))
    elif model == "UVLTrack":
        _set_nested(cfg, "MODEL.BACKBONE.LANGUAGE.TYPE", str(checkpoints / "pretrain/bert"))
        _set_nested(cfg, "MODEL.BACKBONE.LANGUAGE.VOCAB_PATH", str(checkpoints / "pretrain/bert"))
        _set_nested(cfg, "MODEL.BACKBONE.PRETRAINED_PATH", str(checkpoints / "pretrain/mae_pretrain_vit_base.pth"))
    elif model == "DUTrack":
        _set_nested(cfg, "MODEL.BACKBONE.BERT_DIR", str(checkpoints / "pretrained_models/bert-base-cased"))
        _set_nested(cfg, "MODEL.BACKBONE.BLIP_DIR", str(checkpoints / "pretrained_models/blip-image-captioning-base"))
    elif model == "UETrack":
        _set_nested(
            cfg,
            "MODEL.ENCODER.PRETRAIN_TYPE",
            str(checkpoints / "pretrained_models/fast_itpn_tiny_1600e_1k.pt"),
        )
        _set_nested(cfg, "MODEL.TEXT_ENCODER.TYPE", str(checkpoints / "pretrained_models/ViT-L-14.pt"))


def build(context: AdapterContext, task: Any = None) -> Any:
    """Construct one unchanged upstream PyTracking-style tracker."""

    if context.model not in _SETTINGS:
        raise AdapterConfigurationError(
            f"pytracking_native does not handle {context.model}; supported={sorted(_SETTINGS)}"
        )
    setting = _SETTINGS[context.model]
    repo = Path(context.repo).resolve()
    checkpoint = _checkpoint(context)
    if context.model == "UVLTrack":
        import numpy as np

        for alias, value in (("float", float), ("int", int), ("bool", bool)):
            if alias not in np.__dict__:
                setattr(np, alias, value)
    if "lib" in sys.modules:
        loaded = Path(getattr(sys.modules["lib"], "__file__", "")).resolve()
        if repo not in loaded.parents:
            raise AdapterConfigurationError(
                f"An incompatible upstream 'lib' package is already loaded from {loaded}; run each model in a separate process"
            )
    sys.path.insert(0, str(repo))
    import torch

    # Some official trainer checkpoints pickle the generated local environment
    # object even though upstream intentionally does not version local.py. Only
    # the object's attribute dictionary is needed while unpickling for inference.
    local_module_name = "lib.train.admin.local"
    local_module_path = repo / "lib" / "train" / "admin" / "local.py"
    if not local_module_path.is_file() and local_module_name not in sys.modules:
        local_module = types.ModuleType(local_module_name)
        environment_settings = type("EnvironmentSettings", (), {})
        environment_settings.__module__ = local_module_name
        local_module.EnvironmentSettings = environment_settings
        sys.modules[local_module_name] = local_module

    # The upstream repositories predate PyTorch 2.6 and call torch.load()
    # without weights_only. Their native trainer checkpoints include harmless
    # bookkeeping objects in addition to the state dict. This process only
    # reaches files explicitly supplied through --checkpoint.
    if not getattr(torch.load, "_panouav_legacy_default", False):
        original_torch_load = torch.load

        def legacy_torch_load(*args, **kwargs):
            kwargs.setdefault("weights_only", False)
            return original_torch_load(*args, **kwargs)

        legacy_torch_load._panouav_legacy_default = True
        torch.load = legacy_torch_load
    if "torch._six" not in sys.modules:
        torch_six = types.ModuleType("torch._six")
        torch_six.string_classes = (str, bytes)
        torch_six.int_classes = (int,)
        sys.modules["torch._six"] = torch_six
    for legacy_name in ("Mapping", "Sequence", "Iterable", "MutableMapping"):
        if not hasattr(collections, legacy_name):
            setattr(collections, legacy_name, getattr(collections.abc, legacy_name))
    stem = setting["stem"]
    variant = context.config.get("variant") or setting["variant"]
    yaml_path = repo / "experiments" / stem / f"{variant}.yaml"
    if not yaml_path.is_file():
        raise AdapterConfigurationError(f"Missing native experiment config: {yaml_path}")
    previous_cwd = Path.cwd()
    try:
        os.chdir(repo)
        config_module = importlib.import_module(f"lib.config.{stem}.config")
        config_module.update_config_from_file(str(yaml_path))
        cfg = config_module.cfg
        required = get_model_spec(context.model).mode_settings.get(context.mode, {}).get("required_config", {})
        for key, value in required.items():
            _set_nested(cfg, key, value)
        _patch_dependency_paths(context.model, cfg, context)
        params = SimpleNamespace(
            cfg=cfg,
            checkpoint=str(checkpoint),
            template_factor=cfg.TEST.TEMPLATE_FACTOR,
            template_size=cfg.TEST.TEMPLATE_SIZE,
            search_factor=cfg.TEST.SEARCH_FACTOR,
            search_size=cfg.TEST.SEARCH_SIZE,
            grounding_factor=getattr(cfg.TEST, "GROUNDING_FACTOR", getattr(cfg.TEST, "SEARCH_FACTOR", 1.0)),
            grounding_size=getattr(cfg.TEST, "GROUNDING_SIZE", getattr(cfg.TEST, "SEARCH_SIZE", 256)),
            debug=0,
            save_all_boxes=False,
            first_frame=1,
            device="cuda",
            yaml_name=variant,
        )
        if context.model == "JointNLT":
            # The final tracker supplies the complete Swin state. Avoid a
            # redundant network download during native model construction.
            visual = importlib.import_module("lib.models.visual_model.swin_transformer")
            visual._cfg[cfg.MODEL.VISUAL.BACKBONE].pop("url", None)
        if context.model == "MCITrack":
            # A strict full-tracker load follows construction. Do not first
            # load the training-only Fast-iTPN file from an upstream hardcoded
            # path. The flag belongs to the encoder module, not distributed IO.
            encoder = importlib.import_module("lib.models.mcitrack.encoder")
            original_is_main = encoder.is_main_process
            encoder.is_main_process = lambda: False
        try:
            tracker_module = importlib.import_module(f"lib.test.tracker.{stem}")
            tracker_class = tracker_module.get_tracker_class()
            signature = inspect.signature(tracker_class)
            tracker = tracker_class(params, setting.get("dataset_name", "PanoUAV")) if len(signature.parameters) >= 2 else tracker_class(params)
        finally:
            if context.model == "MCITrack":
                encoder.is_main_process = original_is_main
        if context.model == "JointNLT" and context.mode == "language":
            from .language_native import JointNLTLanguageTracker
            tracker = JointNLTLanguageTracker(tracker)
        if context.model == "MVLM" and context.mode == "language":
            from .language_native import MVLMLanguageTracker
            tracker = MVLMLanguageTracker(tracker)
        if context.model == "DUTrack":
            from ..initialization import LegacyPaddingTokenizer
            tracker.network.backbone.tokenizer = LegacyPaddingTokenizer(tracker.network.backbone.tokenizer)
        if context.model == "UETrack" and getattr(tracker, "task_index_batch", None) is None:
            import torch
            task_index = 1 if context.mode in {"language", "vl"} else 0
            tracker.task_index_batch = torch.tensor([task_index], device="cuda")
        return tracker
    except AdapterConfigurationError:
        raise
    except Exception as exc:
        raise AdapterConfigurationError(
            f"Could not construct {context.model}/{variant} from {checkpoint}: {exc}"
        ) from exc
    finally:
        os.chdir(previous_cwd)
