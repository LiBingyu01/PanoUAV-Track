"""Strict generic encoder initialization, without task-trained tracker weights."""

from pathlib import Path


class LegacyPaddingTokenizer:
    """Preserve the old Transformers fixed-length padding contract."""

    def __init__(self, tokenizer):
        self.tokenizer = tokenizer

    def __call__(self, *args, **kwargs):
        if kwargs.pop("pad_to_max_length", False):
            kwargs.setdefault("padding", "max_length")
        return self.tokenizer(*args, **kwargs)

    def batch_encode_plus(self, *args, **kwargs):
        return self(*args, **kwargs)

    def __getattr__(self, name):
        return getattr(self.tokenizer, name)


def load_generic_backbone(backbone, path: Path):
    import torch

    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    if "net" in checkpoint or "state_dict" in checkpoint:
        raise ValueError(f"Expected generic encoder initialization, not a tracker: {path}")
    state = checkpoint.get("module", checkpoint.get("model", checkpoint))
    if any(key.startswith(("backbone.", "box_head.", "nl_multi_rpn.")) for key in state):
        raise ValueError(f"Tracker parameters are not permitted for initialization: {path}")
    target = backbone.state_dict()
    selected = {key: value for key, value in state.items() if key in target}
    missing = [key for key in target if key.startswith(("patch_embed.", "blocks.")) and key not in selected]
    if missing:
        raise ValueError(f"Incomplete visual encoder initialization: {missing[:10]}")
    if not selected:
        raise ValueError(f"No encoder weights matched: {path}")
    incompatible = backbone.load_state_dict(selected, strict=False)
    return {
        "policy": "generic_backbone_only",
        "source": str(path.resolve()),
        "loaded_keys": sorted(selected),
        "new_keys": list(incompatible.missing_keys),
        "tracker_weights_loaded": False,
    }
