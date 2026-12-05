import importlib.util
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

import torch

from pano_track.initialization import LegacyPaddingTokenizer, load_generic_backbone


class InitializationTests(unittest.TestCase):
    def test_legacy_padding_preserves_fixed_length_batches(self):
        def tokenizer(text, **kwargs):
            self.assertNotIn("pad_to_max_length", kwargs)
            self.assertEqual(kwargs["padding"], "max_length")
            return [[0] * kwargs["max_length"] for _ in text]
        result = LegacyPaddingTokenizer(tokenizer)(["short", "longer text"],
                                                  pad_to_max_length=True, max_length=16)
        self.assertEqual([len(row) for row in result], [16, 16])

    def test_generic_weights_leave_new_language_layers_unchanged(self):
        model = torch.nn.Module()
        model.patch_embed = torch.nn.Linear(2, 2)
        model.blocks = torch.nn.Linear(2, 2)
        model.language = torch.nn.Linear(2, 2)
        before = model.language.weight.detach().clone()
        state = {k: torch.ones_like(v) for k, v in model.state_dict().items()
                 if not k.startswith("language.")}
        with TemporaryDirectory() as temporary:
            path = Path(temporary) / "encoder.pt"
            torch.save({"module": state}, path)
            report = load_generic_backbone(model, path)
        self.assertTrue(torch.equal(model.patch_embed.weight, torch.ones(2, 2)))
        self.assertTrue(torch.equal(before, model.language.weight))
        self.assertFalse(report["tracker_weights_loaded"])

    def test_tracker_and_incomplete_encoder_are_rejected(self):
        model = torch.nn.Module()
        model.patch_embed = torch.nn.Linear(2, 2)
        with TemporaryDirectory() as temporary:
            path = Path(temporary) / "wrong.pt"
            for checkpoint in ({"net": model.state_dict()}, {"module": {"backbone.weight": torch.ones(2)}},
                               {"module": {"patch_embed.weight": torch.ones(2, 2)}}):
                torch.save(checkpoint, path)
                with self.assertRaises(ValueError):
                    load_generic_backbone(model, path)

    def test_adaptive_trainer_checkpoint_cadence_and_failure(self):
        path = Path(__file__).resolve().parents[1] / "scripts/run_upstream_ltr_training.py"
        spec = importlib.util.spec_from_file_location("ltr_launcher", path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)

        class NativeAdaptiveTrainer:
            def __init__(self, actor, loaders, optimizer, optimizer_adapt, settings):
                self.settings = settings
                self.saved = []

            def save_checkpoint(self):
                self.saved.append(self.epoch)

            def train(self, max_epochs, load_latest=False, fail_safe=True):
                if not fail_safe:
                    raise RuntimeError("training failed")

        module.patch_trainer(NativeAdaptiveTrainer, 100, 5)
        trainer = NativeAdaptiveTrainer(None, [], None, None, SimpleNamespace())
        self.assertTrue(trainer.settings.save_every_epoch)
        for epoch in range(1, 101):
            trainer.epoch = epoch
            trainer.save_checkpoint()
        self.assertEqual(trainer.saved, list(range(5, 101, 5)))
        with self.assertRaisesRegex(RuntimeError, "training failed"):
            trainer.train(100, load_latest=True, fail_safe=True)


if __name__ == "__main__":
    unittest.main()
