"""Persist native epoch loss across all ranks for checkpoint selection."""

import json
import math
from pathlib import Path
import re


def loss_totals(stats):
    """Return loss sum and sample count, including all DUTrack search frames."""
    if "Loss/total" in stats:
        names = ["Loss/total"]
    elif "Loss/Total" in stats:
        names = ["Loss/Total"]
    else:
        names = sorted(name for name in stats if re.fullmatch(r"\d+frame_Loss/total", name))
    if not names:
        raise ValueError("No native total loss available for checkpoint selection")
    meters = [stats[name] for name in names]
    counts = [int(meter.count) for meter in meters]
    if not counts[0] or len(set(counts)) != 1:
        raise ValueError(f"Invalid loss sample counts: {dict(zip(names, counts))}")
    total = sum(float(meter.sum) for meter in meters)
    if not math.isfinite(total):
        raise ValueError("Non-finite checkpoint selection loss")
    return total, counts[0]


def patch_epoch_proxy(trainer_class, path: Path):
    """Collect after the train loader, before native meters reset each epoch."""
    original_cycle = trainer_class.cycle_dataset

    def cycle_dataset(self, loader):
        result = original_cycle(self, loader)
        if not loader.training:
            return result
        import torch
        import torch.distributed as dist

        total, count = loss_totals(self.stats[loader.name])
        distributed = dist.is_available() and dist.is_initialized()
        device = self.device if distributed and dist.get_backend() == "nccl" else "cpu"
        totals = torch.tensor([total, count], dtype=torch.float64, device=device)
        if distributed:
            dist.all_reduce(totals, op=dist.ReduceOp.SUM)
        total, count = totals.tolist()
        score = total / count
        if not math.isfinite(score):
            raise ValueError("Non-finite distributed checkpoint selection loss")
        if not distributed or dist.get_rank() == 0:
            document = json.loads(path.read_text()) if path.is_file() else {
                "schema_version": 1,
                "metric": "global_mean_native_train_loss",
                "epochs": {},
            }
            document["epochs"][str(self.epoch)] = {
                "loss": score,
                "samples": int(count),
                "world_size": dist.get_world_size() if distributed else 1,
            }
            path.parent.mkdir(parents=True, exist_ok=True)
            temporary = path.with_suffix(path.suffix + ".tmp")
            temporary.write_text(json.dumps(document, indent=2) + "\n")
            temporary.replace(path)
            print(f"[checkpoint-proxy] epoch={self.epoch} loss={score:.8f} samples={int(count)}", flush=True)
        return result

    trainer_class.cycle_dataset = cycle_dataset
