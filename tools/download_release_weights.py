#!/usr/bin/env python3
"""Download the published PanoUAV-Track checkpoints and runtime initials."""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
from pathlib import Path

from huggingface_hub import hf_hub_download

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "weights" / "manifest.json"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", choices=("OtherModel_noft", "PUTrack", "OtherModel_ft", "all"), default="all")
    parser.add_argument("--model", help="Only download entries for one model")
    parser.add_argument("--output", type=Path, default=ROOT / "checkpoints_pretrained")
    parser.add_argument("--initialization", action="store_true", help="Also run the backbone/auxiliary downloader")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    manifest = json.loads(MANIFEST.read_text())
    selected = [x for x in manifest["weights"] if args.repo == "all" or x["repo"] == args.repo]
    if args.model:
        selected = [x for x in selected if x["model"] == args.model]
    for item in selected:
        repo_id = manifest["repositories"][item["repo"]].rsplit("/", 2)[-2] + "/" + manifest["repositories"][item["repo"]].rsplit("/", 1)[-1]
        destination = args.output / item["target"]
        if destination.is_file():
            print(f"present {item['model']}: {destination} sha256={sha256(destination)}")
            continue
        print(f"download {repo_id}:{item['target']} -> {destination}")
        if args.dry_run:
            continue
        destination.parent.mkdir(parents=True, exist_ok=True)
        cached = hf_hub_download(repo_id=repo_id, filename=item["target"], repo_type="model")
        shutil.copy2(cached, destination)
        print(f"saved {destination} sha256={sha256(destination)}")
    if args.initialization:
        import subprocess
        subprocess.run(["python", str(ROOT / "scripts" / "download_checkpoints.py"), "--download"], check=True)


if __name__ == "__main__":
    main()
