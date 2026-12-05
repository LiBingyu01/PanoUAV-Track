from pathlib import Path
import json
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest

from pano_track.checkpoint_proxy import loss_totals, patch_epoch_proxy

from scripts.select_checkpoint_candidates import (
    checkpoint_epoch,
    parse_ltr_scores,
    parse_epoch_scores,
    parse_trackit_scores,
    select_candidates,
)


class CheckpointCandidateTests(unittest.TestCase):
    def test_checkpoint_epoch_prefers_filename_over_experiment_directory(self):
        path = Path("experiments/vitb_ep300/OSTrack_ep0005.pth.tar")
        self.assertEqual(checkpoint_epoch(path), 5)

    def test_trackit_train_loss(self):
        with tempfile.TemporaryDirectory() as directory:
            log = Path(directory) / "log.txt"
            log.write_text(
                "Epoch: [4] [232/234] loss: 3.0 (3.25)\n"
                "Epoch: [4] [233/234] loss: 3.0 (3.20)\n"
                "Epoch: [9] [233/234] loss: 2.0 (2.75)\n"
            )
            self.assertEqual(parse_trackit_scores(log), {4: 3.20, 9: 2.75})

    def test_ltr_averages_final_rank_lines(self):
        with tempfile.TemporaryDirectory() as directory:
            log = Path(directory) / "train.log"
            log.write_text(
                "[train: 5, 9 / 10] Loss/total: 9.0\n"
                "[train: 5, 10 / 10] Loss/total: 4.0\n"
                "[train: 5, 10 / 10] Loss/total: 2.0\n"
            )
            self.assertEqual(parse_ltr_scores(log), {5: 3.0})

    def test_latest_fallback(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            paths = []
            for epoch in (5, 10, 15):
                path = root / f"model_ep{epoch:04d}.pth.tar"
                path.touch()
                paths.append(path)
            selected, _, strategy = select_candidates(paths, {5: 4.0}, 2)
            self.assertEqual([path.name for path in selected], ["model_ep0005.pth.tar", "model_ep0015.pth.tar"])
            self.assertEqual(strategy, "lowest_proxy_loss_then_latest_fallback")

    def test_dutrack_uses_both_search_frame_losses(self):
        with tempfile.TemporaryDirectory() as directory:
            log = Path(directory) / "train.log"
            log.write_text(
                "[train: 5, 10 / 10] 0frame_Loss/total: 1.0 , 1frame_Loss/total: 100.0\n"
                "[train: 10, 10 / 10] 0frame_Loss/total: 2.0 , 1frame_Loss/total: 1.0\n"
            )
            scores = parse_ltr_scores(log)
            self.assertEqual(scores, {5: 101.0, 10: 3.0})
            selected, _, _ = select_candidates(
                [Path("DUTrack_ep0005.pth.tar"), Path("DUTrack_ep0010.pth.tar")], scores, 1
            )
            self.assertEqual(selected[0].name, "DUTrack_ep0010.pth.tar")

    def test_proxy_preserves_sample_weighted_loss_and_replaces_resumed_epoch(self):
        class Trainer:
            device = "cpu"
            epoch = 5

            def cycle_dataset(self, loader):
                self.stats = {loader.name: {
                    "0frame_Loss/total": SimpleNamespace(sum=10.0, count=4),
                    "1frame_Loss/total": SimpleNamespace(sum=6.0, count=4),
                }}

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "epoch_proxy.json"
            path.write_text(json.dumps({"metric": "global_mean_native_train_loss", "epochs": {
                "5": {"loss": 99, "samples": 4}, "10": {"loss": 3, "samples": 4},
            }}))
            patch_epoch_proxy(Trainer, path)
            trainer = Trainer()
            trainer.cycle_dataset(SimpleNamespace(name="train", training=True))
            self.assertEqual(parse_epoch_scores(path), {5: 4.0, 10: 3.0})
            self.assertEqual(json.loads(path.read_text())["epochs"]["5"]["samples"], 4)
            self.assertEqual(loss_totals(trainer.stats["train"]), (16, 4))

    def test_best_ignores_stale_val_and_requires_all_current_candidates(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            checkpoint_dir = root / "checkpoints"
            checkpoint_dir.mkdir()
            selected = []
            for epoch, auc in ((5, 99), (85, 50), (90, 51), (95, 52)):
                checkpoint = checkpoint_dir / f"UETrack_ep{epoch:04d}.pth.tar"
                checkpoint.touch()
                evaluation = root / "val" / checkpoint.name / "evaluations/UETrack/val.json"
                evaluation.parent.mkdir(parents=True)
                evaluation.write_text(json.dumps({"metrics": {"AUC(%)": auc}}))
                if epoch != 5:
                    selected.append({"path": str(checkpoint)})
            manifest = root / "candidates.json"
            manifest.write_text(json.dumps({"selected": selected}))
            command = [sys.executable, str(Path(__file__).resolve().parents[1] / "scripts/select_best_checkpoint.py"),
                       "--model", "UETrack", "--checkpoint-dir", str(checkpoint_dir),
                       "--evaluation-root", str(root / "val"), "--candidate-manifest", str(manifest),
                       "--out", str(root / "best.json")]
            subprocess.run(command, check=True, capture_output=True)
            best = json.loads((root / "best.json").read_text())
            self.assertEqual(Path(best["best"]["checkpoint"]).name, "UETrack_ep0095.pth.tar")
            self.assertEqual(len(best["candidates"]), 3)
            evaluation.unlink()
            failed = subprocess.run(command, capture_output=True, text=True)
            self.assertNotEqual(failed.returncode, 0)
            self.assertIn("Missing candidate validation", failed.stderr)


if __name__ == "__main__":
    unittest.main()
