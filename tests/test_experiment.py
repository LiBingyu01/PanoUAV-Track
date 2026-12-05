import csv
import json
from pathlib import Path
import tempfile
import unittest

from PIL import Image

from pano_track.experiment import build_inference_task, run_experiment
from pano_track.training import dataset_signature, final_tasks
from pano_track.training import write_split_manifest


class FakeRunner:
    def train_epoch(self, dataset, epoch):
        self.seen = len(dataset)
        return {"loss": 1.0 / epoch}

    def predict(self, task, split):
        return [dict(bbox=list(task.init_bbox)) for _ in task.frames], 1.0

    def save_checkpoint(self, path, epoch, val_metrics):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps({"epoch": epoch, "val": dict(val_metrics)}))

    def load_checkpoint(self, path):
        self.loaded = Path(path)


class ExperimentTest(unittest.TestCase):
    def test_train_val_best_test_lifecycle(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "final"
            for split in ("train", "val", "test"):
                for domain in ("light", "night", "simulation"):
                    name = f"{domain}_sample"
                    (root / "split" / domain).mkdir(parents=True, exist_ok=True)
                    split_file = root / "split" / domain / f"{split}.txt"
                    previous = split_file.read_text() if split_file.exists() else ""
                    split_file.write_text(previous + name + "\n")
                    (root / split / domain / "sequences" / name).mkdir(parents=True)
                    (root / split / domain / "annotations" / name).mkdir(parents=True)
                    for index in (1, 2):
                        Image.new("RGB", (20, 10), color=(10, 10, 10)).save(
                            root / split / domain / "sequences" / name / f"{index:05d}.jpg"
                        )
                    annotation = root / split / domain / "annotations" / name
                    (annotation / "sequence.json").write_text(json.dumps({
                        "name": name, "num_frames": 2, "width": 20, "height": 10,
                        "projection": "equirectangular", "num_targets": 1,
                    }))
                    (annotation / "objects.json").write_text(json.dumps({"objects": [{
                        "track_id": 1, "category": "car", "caption": "a car", "init_frame": 1,
                        "init_bbox": [2, 2, 4, 3],
                    }]}))
                    with (annotation / "gt.txt").open("w", newline="") as handle:
                        csv.writer(handle).writerows([
                            [1, 1, 2, 2, 4, 3, 1, 0, 0, 0],
                            [2, 1, 2, 2, 4, 3, 1, 0, 0, 0],
                        ])
            runner = FakeRunner()
            summary = run_experiment(
                runner,
                root,
                "Fake",
                Path(tmp) / "runs",
                epochs=6,
                validation_interval=5,
            )
            best = Path(summary["best_checkpoint"])
            self.assertTrue(best.is_file())
            self.assertTrue((best.parent.parent / "test_best.json").is_file())
            self.assertEqual(summary["validation_interval"], 5)
            self.assertEqual(
                sorted(path.name for path in best.parent.glob("epoch_*.pt")),
                ["epoch_0005.pt", "epoch_0006.pt"],
            )
            self.assertEqual(runner.seen, 6)
            self.assertEqual(runner.loaded, best)
            task = final_tasks(root, "test")[0]
            tasks = final_tasks(root, "test")
            signature = dataset_signature(tasks)
            self.assertEqual(len(signature), 64)
            self.assertEqual(signature, dataset_signature(tasks))
            language_task = build_inference_task(task, "language")
            self.assertIsNone(language_task.init_bbox)
            self.assertFalse(hasattr(language_task, "ground_truth"))
            manifest_path = Path(tmp) / "language_test.json"
            write_split_manifest(
                root,
                "test",
                manifest_path,
                mode="language",
                include_ground_truth=False,
            )
            manifest = json.loads(manifest_path.read_text())
            self.assertFalse(manifest["ground_truth_available"])
            self.assertIsNone(manifest["tasks"][0]["init_bbox"])
            self.assertNotIn("ground_truth", manifest["tasks"][0])


if __name__ == "__main__":
    unittest.main()
