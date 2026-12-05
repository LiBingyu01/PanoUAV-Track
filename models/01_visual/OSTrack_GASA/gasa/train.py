"""Train the native OSTrack network used by GASA on PanoUAV.

LAPS/SASC remain inference operations, as in the existing GASA implementation.
Only the MAE encoder checkpoint in checkpoints/OSTrack initializes the model;
the tracking head retains the upstream random initialization.
"""
from argparse import Namespace
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[4]
REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import run_upstream_ltr_training as native


def main():
    # Load the real plotting package before native.main adds the model repo
    # to sys.path; its inference-only matplotlib stub cannot import datasets.
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.collections
    import matplotlib.patches
    import matplotlib.pyplot

    native.MODELS["OSTrack_GASA"] = {
        "repo": str(REPO.relative_to(ROOT)),
        "script": "ostrack",
        "variant": "vitb_256_mae_ce_32x4_ep300",
    }
    original_override = native._override_config

    def configure(cfg, args):
        if args.model != "OSTrack_GASA":
            raise ValueError("This entry point trains OSTrack_GASA only")
        # Reuse the existing OSTrack optimization and encoder-only policy.
        schedule = original_override(cfg, Namespace(**{**vars(args), "model": "OSTrack"}))
        source = ROOT / "checkpoints/OSTrack/pretrained_models/mae_pretrain_vit_base.pth"
        if not source.is_file():
            raise FileNotFoundError(source)
        # The upstream builder distinguishes tracker weights by 'OSTrack'
        # in the path. Resolve this encoder symlink to its shared MAE path.
        resolved = source.resolve()
        if "OSTrack" in str(resolved):
            raise ValueError("Encoder path would trigger upstream full-tracker loading")
        cfg.MODEL.PRETRAIN_FILE = str(resolved)
        schedule["model"] = args.model
        schedule["checkpoint_selection"] = "periodic_training_checkpoints; evaluation_is_separate"
        schedule["initialization"] = {
            "policy": "generic_encoder_initialization_only",
            "requested_path": str(source),
            "resolved_path": str(resolved),
            "sha256": native._sha256(resolved),
            "tracker_weights_loaded": False,
            "tracking_head": "upstream_random_initialization",
        }
        schedule["gasa"] = {
            "stage": "inference_only",
            "trainable_parameters": 0,
            "config": json.loads((REPO / "configs/default.json").read_text()),
        }
        schedule["batch_size_per_gpu"] = args.batch_size
        schedule["world_size"] = int(os.environ.get("WORLD_SIZE", "1"))
        schedule["global_batch_size"] = args.batch_size * schedule["world_size"]
        schedule["samples_per_epoch"] = args.samples_per_epoch
        schedule["seed"] = args.seed
        if int(os.environ.get("RANK", "0")) == 0:
            (args.output / "effective_config.json").write_text(json.dumps(cfg, indent=2) + "\n")
        return schedule

    native._override_config = configure
    if not any(arg == "--model" or arg.startswith("--model=") for arg in sys.argv[1:]):
        sys.argv.extend(["--model", "OSTrack_GASA"])
    native.main()


if __name__ == "__main__":
    main()
