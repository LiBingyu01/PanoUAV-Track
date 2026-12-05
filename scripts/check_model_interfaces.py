#!/usr/bin/env python3
"""Audit registered model APIs and optionally print one native task request."""

import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from pano_track.benchmark import DOMAINS, SPLITS, iter_final_tasks
from pano_track.model_interfaces import (
    PromptMode,
    audit_model_sources,
    build_sequence_request,
    get_model_spec,
    load_model_specs,
)


def select_task(args):
    names = [args.sequence] if args.sequence else None
    for task in iter_final_tasks(
        args.final_root,
        args.split,
        domains=[args.domain],
        sequence_names=names,
        check_files=args.check_files,
    ):
        if args.track_id is None or task.track_id == args.track_id:
            return task
    raise ValueError("No target task matched the requested split/domain/sequence/track")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", help="Print a sample request for this registered model")
    parser.add_argument("--mode", choices=[mode.value for mode in PromptMode])
    parser.add_argument("--final-root", type=Path, default=Path("data/final"))
    parser.add_argument("--split", choices=SPLITS, default="test")
    parser.add_argument("--domain", choices=DOMAINS, default="light")
    parser.add_argument("--sequence")
    parser.add_argument("--track-id", type=int)
    parser.add_argument("--check-files", action="store_true")
    args = parser.parse_args()

    specs = load_model_specs()
    audit = audit_model_sources(specs.values())
    print(json.dumps(audit, indent=2))
    if audit["failures"]:
        raise SystemExit(1)

    print("\nMODEL\tADAPTER\tPAPER\tAPPROVED\tSTATUS")
    for spec in specs.values():
        print(
            f"{spec.name}\t{spec.adapter_kind}\t{','.join(spec.paper_modes) or '-'}\t"
            f"{','.join(spec.benchmark_modes) or '-'}\t{spec.status}"
        )

    if args.model:
        if args.mode is None:
            parser.error("--mode is required with --model")
        spec = get_model_spec(args.model)
        task = select_task(args)
        request = build_sequence_request(spec, task, PromptMode(args.mode))
        frames = request.pop("frames")
        request["frame_count"] = len(frames)
        request["frame_preview"] = frames if len(frames) <= 4 else [frames[0], frames[1], frames[-1]]
        print("\nSAMPLE_REQUEST")
        print(json.dumps(request, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
