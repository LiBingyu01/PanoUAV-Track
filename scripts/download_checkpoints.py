#!/usr/bin/env python3
"""Download and verify paper-compatible initialization dependencies.

Every selected model gets an isolated ``checkpoints/<model>`` tree. Common
immutable weights are stored once under ``checkpoints/shared`` and linked into
the model tree at the path expected by its default upstream configuration.
"""

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import shutil
from typing import List, Optional
import urllib.request


ROOT = Path(__file__).resolve().parents[1]
GOOD_STATUSES = {"present", "downloaded", "linked", "present_copy"}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def verify_file(path: Path, expected: Optional[str] = None) -> dict:
    if not path.is_file():
        return {"status": "missing", "path": str(path)}
    digest = sha256(path)
    if expected and digest != expected:
        return {
            "status": "checksum_mismatch",
            "path": str(path),
            "sha256": digest,
            "expected_sha256": expected,
        }
    return {
        "status": "present",
        "path": str(path),
        "sha256": digest,
        "bytes": path.stat().st_size,
    }


def inspect_file(path: Path, expected: Optional[str] = None) -> dict:
    checked = verify_file(path, expected)
    partials = sorted(path.parent.glob(path.name + "*.part")) if path.parent.is_dir() else []
    if checked["status"] == "missing" and partials:
        return {
            "status": "partial",
            "path": str(path),
            "partial_paths": [str(partial) for partial in partials],
            "partial_bytes": sum(partial.stat().st_size for partial in partials),
        }
    return checked


def _remote_size(url: str) -> tuple:
    request = urllib.request.Request(
        url,
        headers={"User-Agent": "PanoUAV-Track/2.0", "Range": "bytes=0-0"},
    )
    with urllib.request.urlopen(request, timeout=120) as response:
        content_range = response.headers.get("Content-Range", "")
        if response.status == 206 and "/" in content_range:
            return int(content_range.rsplit("/", 1)[1]), True
        length = response.headers.get("Content-Length")
        return (int(length), False) if length else (None, False)


def _download_range(url: str, start: int, end: int, path: Path) -> None:
    expected = end - start + 1
    if path.is_file() and path.stat().st_size == expected:
        return
    if path.exists():
        path.unlink()
    request = urllib.request.Request(
        url,
        headers={
            "User-Agent": "PanoUAV-Track/2.0",
            "Range": f"bytes={start}-{end}",
        },
    )
    with urllib.request.urlopen(request, timeout=120) as response, path.open("wb") as handle:
        if response.status != 206:
            raise RuntimeError(f"Server ignored byte range {start}-{end}")
        shutil.copyfileobj(response, handle, length=1024 * 1024)
    if path.stat().st_size != expected:
        raise RuntimeError(
            f"Incomplete range {start}-{end}: got {path.stat().st_size}, expected {expected}"
        )


def _download_to_partial(url: str, partial: Path, workers: int = 4) -> None:
    total, supports_ranges = _remote_size(url)
    completed = partial.stat().st_size if partial.exists() else 0
    if total is not None and completed > total:
        raise RuntimeError(f"Partial file is larger than remote object: {completed} > {total}")
    if total is not None and completed == total:
        return

    if supports_ranges and total is not None:
        remaining = total - completed
        chunk_size = max(8 * 1024 * 1024, (remaining + workers - 1) // workers)
        ranges = []
        start = completed
        while start < total:
            end = min(total - 1, start + chunk_size - 1)
            ranges.append((start, end, partial.with_name(f"{partial.name}.{len(ranges):03d}")))
            start = end + 1
        with ThreadPoolExecutor(max_workers=min(workers, len(ranges))) as pool:
            futures = [pool.submit(_download_range, url, start, end, path) for start, end, path in ranges]
            for future in futures:
                future.result()
        with partial.open("ab") as output:
            for _start, _end, path in ranges:
                with path.open("rb") as source:
                    shutil.copyfileobj(source, output, length=1024 * 1024)
                path.unlink()
        return

    headers = {"User-Agent": "PanoUAV-Track/2.0"}
    if completed:
        headers["Range"] = f"bytes={completed}-"
    request = urllib.request.Request(url, headers=headers)
    with urllib.request.urlopen(request, timeout=120) as response:
        append = completed > 0 and response.status == 206
        with partial.open("ab" if append else "wb") as handle:
            shutil.copyfileobj(response, handle, length=1024 * 1024)


def download_http(artifact: dict, destination: Path) -> dict:
    existing = verify_file(destination, artifact.get("sha256"))
    if existing["status"] in ("present", "checksum_mismatch"):
        return existing
    destination.parent.mkdir(parents=True, exist_ok=True)
    partial = destination.with_suffix(destination.suffix + ".part")
    try:
        _download_to_partial(artifact["url"], partial)
        checked = verify_file(partial, artifact.get("sha256"))
        if checked["status"] != "present":
            partial.unlink(missing_ok=True)
            return checked
        partial.rename(destination)
        checked.update(status="downloaded", path=str(destination))
        return checked
    except Exception as exc:
        return {"status": "download_failed", "path": str(destination), "error": str(exc)}


def link_shared(source: Path, destination: Path) -> dict:
    if destination.is_symlink():
        if destination.resolve() == source.resolve():
            return {"status": "linked", "path": str(destination), "source": str(source)}
        return {"status": "conflict", "path": str(destination), "source": str(source)}
    if destination.exists():
        if destination.is_file() and sha256(destination) == sha256(source):
            return {"status": "present_copy", "path": str(destination), "source": str(source)}
        return {"status": "conflict", "path": str(destination), "source": str(source)}
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.symlink_to(os.path.relpath(source, destination.parent))
    return {"status": "linked", "path": str(destination), "source": str(source)}


def snapshot_present(destination: Path, expected_files: List[str]) -> bool:
    return bool(expected_files) and all((destination / name).is_file() for name in expected_files)


def prepare_model_artifact(artifact: dict, model_dir: Path, do_download: bool) -> dict:
    destination = model_dir / artifact["path"]
    method = artifact.get("method", "http")
    base = dict(artifact, path=str(destination))

    if method == "manual":
        checked = inspect_file(destination, artifact.get("sha256"))
        if checked["status"] == "missing":
            checked["status"] = "manual_required"
        return dict(base, **checked)
    if method == "http":
        checked = (
            download_http(artifact, destination)
            if do_download
            else inspect_file(destination, artifact.get("sha256"))
        )
        return dict(base, **checked)
    if method == "gdrive":
        checked = inspect_file(destination, artifact.get("sha256"))
        if checked["status"] in ("present", "checksum_mismatch") or not do_download:
            if checked["status"] == "missing":
                checked["status"] = "not_downloaded"
            return dict(base, **checked)
        try:
            import gdown

            destination.parent.mkdir(parents=True, exist_ok=True)
            result = gdown.download(
                id=artifact["file_id"], output=str(destination), quiet=False, resume=True
            )
            if result is None:
                raise RuntimeError("gdown did not return a downloaded path")
            checked = verify_file(destination, artifact.get("sha256"))
            if checked["status"] == "present":
                checked["status"] = "downloaded"
            return dict(base, **checked)
        except ImportError:
            return dict(
                base,
                status="missing_tool",
                error="Install gdown to download Google Drive files",
            )
        except Exception as exc:
            return dict(base, status="download_failed", error=str(exc))
    if method in ("hf_file", "hf_snapshot"):
        expected = artifact.get("expected_files", [])
        if method == "hf_file":
            checked = verify_file(destination, artifact.get("sha256"))
            if checked["status"] == "present" or not do_download:
                if checked["status"] == "missing":
                    checked["status"] = "not_downloaded"
                return dict(base, **checked)
        elif snapshot_present(destination, expected):
            return dict(base, status="present")
        elif not do_download:
            return dict(base, status="auth_required" if artifact.get("gated") else "not_downloaded")
        try:
            from huggingface_hub import hf_hub_download, snapshot_download

            destination.parent.mkdir(parents=True, exist_ok=True)
            if method == "hf_file":
                cached = Path(
                    hf_hub_download(repo_id=artifact["repo_id"], filename=artifact["filename"])
                )
                linked = link_shared(cached, destination)
                if linked["status"] == "linked":
                    linked["status"] = "downloaded"
                return dict(base, **linked)
            snapshot_download(
                repo_id=artifact["repo_id"],
                local_dir=destination,
                allow_patterns=artifact.get("allow_patterns"),
            )
            status = "downloaded" if snapshot_present(destination, expected) else "incomplete"
            return dict(base, status=status)
        except Exception as exc:
            status = "auth_required" if artifact.get("gated") else "download_failed"
            return dict(base, status=status, error=str(exc))
    return dict(base, status="invalid_method", error=f"Unknown method: {method}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model", action="append", help="Only prepare selected model folders (repeatable)"
    )
    parser.add_argument(
        "--manifest", type=Path, default=ROOT / "configs" / "checkpoints.json"
    )
    parser.add_argument("--download", action="store_true", help="Download missing public artifacts")
    parser.add_argument(
        "--strict", action="store_true", help="Exit nonzero unless every selected model is ready"
    )
    parser.add_argument(
        "--exclude-ssia",
        action="store_true",
        help="Exclude *_SSIA placeholders from the implicit all-model selection",
    )
    args = parser.parse_args()

    document = json.loads(args.manifest.read_text())
    if document.get("schema_version") != 2:
        parser.error("Expected checkpoint manifest schema_version 2")
    model_records = document["models"]
    selected = set(args.model) if args.model else set(model_records)
    if args.exclude_ssia:
        selected = {name for name in selected if not name.endswith("_SSIA")}
    unknown = selected - set(model_records)
    if unknown:
        parser.error(f"Unknown model(s): {sorted(unknown)}")

    checkpoint_root = ROOT / document.get("root", "checkpoints")
    checkpoint_root.mkdir(parents=True, exist_ok=True)
    shared_by_name = {item["name"]: item for item in document.get("shared_artifacts", [])}
    if len(shared_by_name) != len(document.get("shared_artifacts", [])):
        parser.error("Duplicate shared artifact name")
    required_shared = {
        link["artifact"]
        for model in selected
        for link in model_records[model].get("links", [])
    }
    missing_shared = required_shared - set(shared_by_name)
    if missing_shared:
        parser.error(f"Unknown shared artifacts: {sorted(missing_shared)}")

    shared_status = {}
    for name in sorted(required_shared):
        artifact = shared_by_name[name]
        destination = checkpoint_root / artifact["relative_path"]
        if artifact.get("method", "http") == "http":
            record = (
                download_http(artifact, destination)
                if args.download
                else inspect_file(destination, artifact.get("sha256"))
            )
        else:
            shared_artifact = dict(artifact, path=artifact["relative_path"])
            record = prepare_model_artifact(shared_artifact, checkpoint_root, args.download)
        shared_status[name] = dict(artifact, **record)
        print(f"shared/{name}: {record['status']}")

    model_status = {}
    for model in sorted(selected):
        definition = model_records[model]
        model_dir = checkpoint_root / model
        model_dir.mkdir(parents=True, exist_ok=True)
        dependencies = []
        available = definition.get("available", True)
        if available:
            for link in definition.get("links", []):
                source_record = shared_status[link["artifact"]]
                if source_record["status"] in GOOD_STATUSES:
                    source = checkpoint_root / shared_by_name[link["artifact"]]["relative_path"]
                    linked = link_shared(source, model_dir / link["path"])
                else:
                    linked = {
                        "status": "dependency_missing",
                        "path": str(model_dir / link["path"]),
                    }
                dependencies.append(dict(link, **linked))
            for artifact in definition.get("artifacts", []):
                dependencies.append(prepare_model_artifact(artifact, model_dir, args.download))

        ready = bool(available) and all(
            item["status"] in GOOD_STATUSES for item in dependencies
        )
        payload = {
            "schema_version": 2,
            "model": model,
            "source_url": definition.get("source_url"),
            "default_variant": definition.get("default_variant"),
            "available": available,
            "ready": ready,
            "reason": definition.get("reason"),
            "dependencies": dependencies,
        }
        (model_dir / "manifest.json").write_text(
            json.dumps(payload, indent=2, ensure_ascii=False) + "\n"
        )
        dependency_lines = "\n".join(
            f"- `{item.get('name', item.get('artifact'))}`: **{item['status']}** at `{item['path']}`"
            for item in dependencies
        ) or "- No dependencies registered."
        (model_dir / "README.md").write_text(
            f"# {model} checkpoints\n\n"
            f"Default upstream variant: `{definition.get('default_variant')}`\n\n"
            f"Source: {definition.get('source_url') or 'not available'}\n\n"
            f"Ready: **{ready}**\n\n"
            f"{dependency_lines}\n"
        )
        model_status[model] = payload
        print(f"{model}: {'ready' if ready else 'incomplete'}")

    status = {
        "schema_version": 2,
        "manifest": str(args.manifest.resolve()),
        "shared": shared_status,
        "models": model_status,
        "ready": all(item["ready"] for item in model_status.values()),
    }
    (checkpoint_root / "download_status.json").write_text(
        json.dumps(status, indent=2, ensure_ascii=False) + "\n"
    )
    if args.strict and not status["ready"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
