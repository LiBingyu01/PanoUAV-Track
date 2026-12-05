#!/usr/bin/env python3
"""Check the portable PanoUAV runtime and registered model dependencies."""

import argparse
import json
from pathlib import Path
import sys
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from pano_track.adapters import DEFAULT_MODES
from pano_track.model_interfaces import get_model_spec


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", nargs="*", choices=sorted(DEFAULT_MODES))
    parser.add_argument("--require-cuda", action="store_true")
    args = parser.parse_args()
    selected = args.models or tuple(DEFAULT_MODES)
    report = {
        "python": sys.version.split()[0],
        "torch": torch.__version__,
        "cuda_available": bool(torch.cuda.is_available()),
        "cuda_devices": torch.cuda.device_count(),
        "models": {},
    }
    if args.require_cuda and not torch.cuda.is_available():
        raise SystemExit("CUDA is required but unavailable")
    for model in selected:
        spec = get_model_spec(model)
        manifest_path = ROOT / "checkpoints" / model / "manifest.json"
        manifest = json.loads(manifest_path.read_text()) if manifest_path.is_file() else {}
        report["models"][model] = {
            "repo": str((ROOT / spec.repo_path).resolve()),
            "repo_exists": (ROOT / spec.repo_path).is_dir(),
            "status": spec.status,
            "benchmark_modes": list(spec.benchmark_modes),
            "checkpoint_manifest": str(manifest_path),
            "checkpoint_ready": bool(manifest.get("ready")),
            "checkpoint_variant": manifest.get("default_variant"),
        }
    print(json.dumps(report, indent=2, ensure_ascii=False))
    bad = [name for name, item in report["models"].items() if not item["repo_exists"]]
    if bad:
        raise SystemExit(f"Missing model repositories: {bad}")


if __name__ == "__main__":
    main()
