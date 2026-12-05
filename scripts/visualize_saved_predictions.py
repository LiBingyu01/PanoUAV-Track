#!/usr/bin/env python3
"""Render saved tracking predictions, without running a model, to H.264 MP4."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
import csv
import hashlib
import json
from pathlib import Path
import random
import subprocess
import sys
import time

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from pano_track.benchmark import iter_final_tasks
from pano_track.geometry import circular_iou
from pano_track.metrics import _frame_segments, _prediction_segments


def aligned_predictions(task, values):
    if isinstance(values, dict):
        return [values.get(str(i), values.get(i)) for i in range(1, len(task.frames) + 1)]
    if len(values) == len(task.frames):
        return values
    if len(values) == len(task.frames) - task.init_frame + 1:
        return [None] * (task.init_frame - 1) + values
    raise ValueError(f"{task.task_id}: cannot align {len(values)} predictions")


def select_tasks(tasks, count, seed):
    """Cover every source when possible; choose remaining targets without scores."""
    if not 1 <= count <= len(tasks):
        raise ValueError(f"count must be between 1 and {len(tasks)}")
    rng = random.Random(seed)
    groups = defaultdict(list)
    for task in sorted(tasks, key=lambda t: t.task_id):
        groups[(task.domain, task.sequence_name)].append(task)
    first = [rng.choice(group) for group in groups.values()]
    if count < len(first):
        selected = rng.sample(first, count)
    else:
        chosen = {t.task_id for t in first}
        remaining = [t for t in tasks if t.task_id not in chosen]
        selected = first + rng.sample(remaining, count - len(first))
    return sorted(selected, key=lambda t: t.task_id)


def draw_boxes(image, segments, color, thickness):
    height, width = image.shape[:2]
    for x, y, w, h in segments:
        left, top = max(0, round(x)), max(0, round(y))
        right, bottom = min(width - 1, round(x + w)), min(height - 1, round(y + h))
        cv2.rectangle(image, (left, top), (right, bottom), color, thickness, cv2.LINE_AA)


def probe(path, expected_frames, width, height, fps):
    result = subprocess.run([
        "ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
        "stream=codec_name,width,height,nb_frames,avg_frame_rate,duration",
        "-of", "json", str(path),
    ], check=True, capture_output=True, text=True)
    stream = json.loads(result.stdout)["streams"][0]
    numerator, denominator = map(float, stream["avg_frame_rate"].split("/"))
    if (stream["codec_name"] != "h264" or int(stream["nb_frames"]) != expected_frames
            or (stream["width"], stream["height"]) != (width, height)
            or abs(numerator / denominator - fps) > 1e-5):
        raise RuntimeError(f"Invalid video {path}: {stream}")
    return stream


def render(job):
    cv2.setNumThreads(1)
    index, task, predictions, output, fps, auc, model, resume = job
    height = task.height + 96
    if resume and output.is_file():
        stream = probe(output, len(task.frames), task.width, height, fps)
    else:
        if output.exists():
            raise FileExistsError(output)
        temporary = output.with_suffix(".part.mp4")
        stderr_path = output.with_suffix(".encode.log")
        with stderr_path.open("w") as stderr:
            process = subprocess.Popen([
                "ffmpeg", "-hide_banner", "-loglevel", "error", "-y",
                "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{task.width}x{height}",
                "-r", str(fps), "-i", "pipe:0", "-an", "-c:v", "libx264",
                "-preset", "veryfast", "-crf", "20", "-threads", "1",
                "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(temporary),
            ], stdin=subprocess.PIPE, stderr=stderr)
            try:
                canvas = np.zeros((height, task.width, 3), dtype=np.uint8)
                for frame_id, (path, prediction, frame) in enumerate(
                    zip(task.frames, predictions, task.ground_truth), 1
                ):
                    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
                    if image is None or image.shape[:2] != (task.height, task.width):
                        raise ValueError(f"Could not decode expected image size: {path}")
                    gt = _frame_segments(frame)
                    pred = _prediction_segments(prediction, task.width) if prediction is not None else ()
                    draw_boxes(image, gt, (0, 215, 255), 3)
                    draw_boxes(image, pred, (70, 255, 40), 2)
                    canvas[:task.height] = image
                    canvas[task.height:] = 18
                    if frame_id < task.init_frame:
                        state = "BEFORE INITIALIZATION - not scored"
                    elif frame_id == task.init_frame:
                        state = "INITIALIZATION - excluded from tracking AUC"
                    elif not gt:
                        state = "GT absent - not scored"
                    else:
                        overlap = circular_iou(pred, gt, task.width, task.height) if pred else 0.0
                        state = f"IoU {overlap:.3f}" + (" | MISSING PREDICTION" if not pred else "")
                    score = "N/A" if auc is None else f"{auc:.2f}%"
                    title = f"{task.domain}/{task.sequence_name} | target {task.track_id}"
                    details = f"{model} | frame {frame_id}/{len(task.frames)} | {state} | task AUC {score}"
                    cv2.putText(canvas, title, (14, task.height + 25), cv2.FONT_HERSHEY_SIMPLEX,
                                0.55, (240, 240, 240), 1, cv2.LINE_AA)
                    cv2.putText(canvas, details, (14, task.height + 54), cv2.FONT_HERSHEY_SIMPLEX,
                                0.65, (240, 240, 240), 1, cv2.LINE_AA)
                    cv2.putText(canvas, "GREEN: prediction", (14, task.height + 82),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (70, 255, 40), 2, cv2.LINE_AA)
                    cv2.putText(canvas, "YELLOW: ground truth", (260, task.height + 82),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 215, 255), 2, cv2.LINE_AA)
                    process.stdin.write(canvas.tobytes())
                process.stdin.close()
                code = process.wait(timeout=120)
                if code:
                    raise RuntimeError(f"ffmpeg exited {code}: {stderr_path.read_text()}")
            except BaseException:
                process.kill()
                process.wait()
                raise
        stream = probe(temporary, len(task.frames), task.width, height, fps)
        temporary.replace(output)
        stderr_path.unlink()
    return {
        "index": index, "task_id": task.task_id, "domain": task.domain,
        "sequence": task.sequence_name, "track_id": task.track_id,
        "frames": len(task.frames), "init_frame": task.init_frame, "fps": fps,
        "width": task.width, "height": height, "AUC(%)": auc,
        "output": output.name, "bytes": output.stat().st_size,
        "duration_seconds": float(stream["duration"]),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--evaluation", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--count", type=int, default=500)
    parser.add_argument("--seed", type=int, default=20261009)
    parser.add_argument("--fps", type=float, default=20)
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    if args.workers < 1 or args.fps <= 0:
        parser.error("workers and fps must be positive")
    document = json.loads(args.predictions.read_text())
    evaluation = json.loads(args.evaluation.read_text())
    predictions = document["predictions"]
    tasks = list(iter_final_tasks(Path(document["data_root"]), document["split"]))
    expected = {task.task_id for task in tasks}
    if expected != set(predictions):
        raise ValueError("Saved prediction tasks do not match the dataset split")
    selected = select_tasks(tasks, args.count, args.seed)
    args.out.mkdir(parents=True, exist_ok=True)
    metadata = {
        "predictions": str(args.predictions.resolve()),
        "prediction_sha256": hashlib.sha256(args.predictions.read_bytes()).hexdigest(),
        "dataset_signature": document.get("dataset_signature"),
        "data_root": document["data_root"], "model": document["model"],
        "seed": args.seed, "fps": args.fps, "fps_note": "Preview playback rate; source metadata has no fps.",
        "selection": "One random target per source sequence, then random remaining targets; no score-based selection.",
        "available_tasks": len(tasks), "selected_tasks": len(selected),
        "unique_source_sequences": len({(t.domain, t.sequence_name) for t in selected}),
        "domain_counts": dict(Counter(t.domain for t in selected)),
        "selected_task_ids": [t.task_id for t in selected],
        "legend": {"green": "saved predicted segments", "yellow": "visible GT segments"},
        "image_note": "Original ERP image preserved; 96-pixel information footer appended.",
    }
    metadata_path = args.out / "selection.json"
    if metadata_path.exists() and json.loads(metadata_path.read_text()) != metadata:
        raise ValueError("Existing output selection differs; use a new output directory")
    metadata_path.write_text(json.dumps(metadata, indent=2) + "\n")
    jobs = []
    for index, task in enumerate(selected, 1):
        output = args.out / f"{index:03d}_{task.domain}_{task.sequence_name}_track-{task.track_id}.mp4"
        auc = evaluation["per_task"][task.task_id]["AUC(%)"]
        jobs.append((index, task, aligned_predictions(task, predictions[task.task_id]),
                     output, args.fps, auc, document["model"], args.resume))
    print(json.dumps({k: v for k, v in metadata.items() if k != "selected_task_ids"}), flush=True)
    records, errors = [], []
    start = time.monotonic()
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(render, job): job[1].task_id for job in jobs}
        with (args.out / "completed.jsonl").open("a") as handle:
            for future in as_completed(futures):
                task_id = futures[future]
                try:
                    record = future.result()
                    records.append(record)
                    handle.write(json.dumps(record) + "\n")
                    handle.flush()
                    print(f"[{len(records)}/{len(jobs)}] {task_id} ({time.monotonic() - start:.0f}s)", flush=True)
                except Exception as exc:
                    errors.append({"task_id": task_id, "error": repr(exc)})
                    print(f"ERROR {task_id}: {exc}", flush=True)
                status = {"completed": len(records), "requested": len(jobs), "errors": errors,
                          "elapsed_seconds": time.monotonic() - start}
                (args.out / "progress.json").write_text(json.dumps(status, indent=2) + "\n")
    records.sort(key=lambda record: record["index"])
    if records:
        with (args.out / "manifest.csv").open("w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(records[0]))
            writer.writeheader()
            writer.writerows(records)
    if errors:
        raise SystemExit(f"{len(errors)} videos failed; inspect progress.json and rerun with --resume")
    print(f"Completed {len(records)} verified MP4 files", flush=True)


if __name__ == "__main__":
    main()
