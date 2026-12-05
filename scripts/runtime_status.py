#!/usr/bin/env python3
"""Report actual runtime closure, separate from initialization dependencies."""

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def formal_result_present(name: str, family: str) -> bool:
    root = ROOT / "results/In-domain_tracking_performance"
    if family == "foundation":
        return (root / "foundation/evaluations" / name / "test.json").is_file()
    candidates = list(root.glob(f"trained/{name}/*/test/evaluations/{name}/test.json"))
    candidates.extend(root.glob(f"trained/{name}/*/test/evaluation.json"))
    return any(path.is_file() for path in candidates)


def main() -> None:
    registry = json.loads((ROOT / "configs/runtime_adapters.json").read_text())
    rows = {}
    for name, item in registry["models"].items():
        manifest_path = ROOT / "checkpoints" / name / "manifest.json"
        manifest = json.loads(manifest_path.read_text()) if manifest_path.is_file() else {}
        family = item["family"]
        inference_factory = item.get("inference_factory")
        inference_entrypoint = item.get("native_inference_entrypoint")
        training_entrypoint = item.get("native_training_entrypoint")
        rows[name] = {
            "family": family,
            "mode": item["mode"],
            "initialization_ready": bool(manifest.get("ready")),
            "inference_factory": inference_factory,
            "native_inference_entrypoint": inference_entrypoint,
            "inference_interface_ready": bool(inference_factory or inference_entrypoint),
            "training_required": family != "foundation",
            "native_training_entrypoint": training_entrypoint,
            "dataloader_verified": item.get("dataloader_verified"),
            "train_val_best_test_interface_ready": bool(training_entrypoint) if family != "foundation" else None,
            "blocker": None if manifest.get("ready") else item.get("blocker"),
            "formal_result_present": formal_result_present(name, family),
        }
    print(json.dumps({"models": rows}, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
