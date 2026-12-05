#!/usr/bin/env python3
"""Publish the release checkpoints to the three Hugging Face model repos."""

from __future__ import annotations

import argparse
import hashlib
import io
import json
from pathlib import Path

from huggingface_hub import HfApi

ROOT = Path(__file__).resolve().parents[1]
SOURCE_ROOT = ROOT.parent
MANIFEST_PATH = ROOT / "weights/manifest.json"


def digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def source_path(item: dict) -> Path:
    return SOURCE_ROOT / item.get("source_override", item["source"])


def readme(repo_name: str, items: list[dict]) -> str:
    lines = [
        f"# PanoUAV-Track — {repo_name}",
        "",
        "Official PanoUAV-Track checkpoints published with the code release.",
        "The tracker code and evaluation protocol are available at "
        "https://github.com/LiBingyu01/PanoUAV-Track.",
        "",
        "| Model | Regime | Variant | File | SHA-256 |",
        "|---|---|---|---|---|",
    ]
    for item in items:
        path = source_path(item)
        checksum = digest(path) if path.is_file() else "pending"
        lines.append(f"| {item['model']} | {item['regime']} | `{item.get('variant', '')}` | `{item['target']}` | `{checksum}` |")
    lines += [
        "",
        "The zero-shot entries are complete released tracker checkpoints and were not fine-tuned on PanoUAV-Track. "
        "The fine-tuned entries were trained on the PanoUAV train split and selected on validation. "
        "Please follow the upstream license for each tracker and checkpoint.",
        "",
        "This model repository contains checkpoints only; the PanoUAV-Track dataset is not uploaded here.",
        "",
        "Dataset: https://huggingface.co/datasets/kkk2026/PanoUAV-Track",
    ]
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", choices=("OtherModel_noft", "PUTrack", "OtherModel_ft", "all"), default="all")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--revision", default="main")
    args = parser.parse_args()
    manifest = json.loads(MANIFEST_PATH.read_text())
    api = HfApi()
    repos = [args.repo] if args.repo != "all" else list(manifest["repositories"])
    for name in repos:
        repo_id = manifest["repositories"][name].rstrip("/").rsplit("/", 1)[-1]
        items = [x for x in manifest["weights"] if x["repo"] == name]
        api.create_repo(repo_id=repo_id if "/" in repo_id else f"kkk2026/{repo_id}", repo_type="model", exist_ok=True)
        full_id = repo_id if "/" in repo_id else f"kkk2026/{repo_id}"
        print(f"publishing {full_id}: {len(items)} files")
        for item in items:
            local = source_path(item)
            if not local.is_file():
                raise FileNotFoundError(f"Missing local checkpoint for {item['model']}: {local}")
            print(f"  {item['target']} ({local.stat().st_size} bytes, {digest(local)})")
            if not args.dry_run:
                api.upload_file(path_or_fileobj=str(local), path_in_repo=item["target"],
                                repo_id=full_id, repo_type="model", revision=args.revision,
                                commit_message=f"Add {item['model']} {item['regime']} checkpoint")
        metadata = readme(name, items)
        if not args.dry_run:
            api.upload_file(path_or_fileobj=io.BytesIO(MANIFEST_PATH.read_bytes()), path_in_repo="weights_manifest.json",
                            repo_id=full_id, repo_type="model", revision=args.revision,
                            commit_message="Add release weight manifest")
            api.upload_file(path_or_fileobj=io.BytesIO(metadata.encode()), path_in_repo="README.md",
                            repo_id=full_id, repo_type="model", revision=args.revision,
                            commit_message="Document checkpoint provenance")


if __name__ == "__main__":
    main()
