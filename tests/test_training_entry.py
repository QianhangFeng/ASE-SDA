"""Integration boundaries for split selection and final checkpoint evaluation."""

import argparse
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import lightningTrain
import pytorch_lightning as pl
import torch
from torch.utils.data import DataLoader


class _DataModule:
    calls = []

    def __init__(self, config):
        self.config = config

    def train_dataloader(self):
        self.calls.append("development")
        return ["development"]

    def val_dataloader(self):
        self.calls.append("validation")
        return ["validation"]

    def test_dataloader(self):
        self.calls.append("evaluation")
        return ["evaluation"]


class _Trainer:
    calls = []

    def __init__(self, **options):
        self.options = options

    def fit(self, model, train_dataloaders, val_dataloaders, ckpt_path):
        self.calls.append(("fit", train_dataloaders, val_dataloaders, ckpt_path))
        for callback in self.options["callbacks"]:
            if isinstance(callback, lightningTrain.ModelCheckpoint):
                callback.best_model_path = "validation-selected.ckpt"

    def test(self, model, dataloaders, ckpt_path):
        self.calls.append(("test", dataloaders, ckpt_path))


class TrainingEntryTests(unittest.TestCase):
    def test_final_evaluation_uses_validation_selected_checkpoint(self):
        _DataModule.calls = []
        _Trainer.calls = []
        config_path = Path(lightningTrain.__file__).parent / "settings" / "settings.yaml"
        args = argparse.Namespace(
            config=config_path, mode="train", encoder=None, epochs=1,
            batch_size=None, num_workers=0, limit_train_batches=None,
            skip_validation=False, exp_name="entry_test", encoder_model=None,
            beats_checkpoint=None, feature_mode=None, offline_cache_root=None,
            checkpoint=None, init_weights=None, smoke=False,
        )
        with tempfile.TemporaryDirectory() as directory, \
             patch.object(lightningTrain, "PROJECT_ROOT", Path(directory)), \
             patch.object(lightningTrain, "parse_args", return_value=args), \
             patch.object(lightningTrain, "Data_iter", _DataModule), \
             patch.object(lightningTrain, "BartCaptionModel", return_value=object()), \
             patch.object(lightningTrain.pl, "Trainer", _Trainer), \
             patch.object(lightningTrain.pl, "seed_everything"), \
             patch.object(lightningTrain, "CSVLogger", side_effect=lambda path, name: str(path)):
            lightningTrain.main()

        self.assertEqual(_DataModule.calls, ["development", "validation", "evaluation"])
        self.assertEqual(_Trainer.calls, [
            ("fit", ["development"], ["validation"], None),
            ("test", ["evaluation"], "validation-selected.ckpt"),
        ])

    def test_lightning_restores_best_validation_checkpoint_for_evaluation(self):
        class TinyDataModule:
            calls = []

            def __init__(self, config):
                pass

            def train_dataloader(self):
                self.calls.append("development")
                return DataLoader(torch.tensor([1.0]), batch_size=1)

            def val_dataloader(self):
                self.calls.append("validation")
                return DataLoader(torch.tensor([1.0]), batch_size=1)

            def test_dataloader(self):
                self.calls.append("evaluation")
                return DataLoader(torch.tensor([1.0]), batch_size=1)

        class TinyModel(pl.LightningModule):
            evaluated_epochs = []

            def __init__(self, config):
                super().__init__()
                self.weight = torch.nn.Parameter(torch.tensor(0.0))
                self.selected_epoch = None

            def training_step(self, batch, batch_idx):
                return (self.weight - batch).square().mean()

            def validation_step(self, batch, batch_idx):
                self.log("val_spider", float(1 - self.current_epoch))

            def test_step(self, batch, batch_idx):
                self.evaluated_epochs.append(self.selected_epoch)
                self.log("eval_spider", float(self.selected_epoch))

            def on_save_checkpoint(self, checkpoint):
                checkpoint["selected_epoch"] = self.current_epoch

            def on_load_checkpoint(self, checkpoint):
                self.selected_epoch = checkpoint["selected_epoch"]

            def configure_optimizers(self):
                return torch.optim.SGD(self.parameters(), lr=0.1)

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            config_path = root / "config.yaml"
            config_path.write_text(
                "exp_name: entry_integration\nseed: 42\n"
                "audio_args: {sr: null}\n"
                "audio_encoder_args: {model_arch: dasheng}\n"
                "data_args: {batch_size: 1, num_workers: 0}\n"
                "optim_args: {lr: 0.1}\n"
                "training: {epochs: 2, accelerator: cpu, devices: 1}\n"
            )
            args = argparse.Namespace(
                config=config_path, mode="train", encoder=None, epochs=None,
                batch_size=None, num_workers=None, limit_train_batches=None,
                skip_validation=False, exp_name=None, encoder_model=None,
                beats_checkpoint=None, feature_mode=None, offline_cache_root=None,
                checkpoint=None, init_weights=None, smoke=False,
            )
            with patch.object(lightningTrain, "PROJECT_ROOT", root), \
                 patch.object(lightningTrain, "parse_args", return_value=args), \
                 patch.object(lightningTrain, "Data_iter", TinyDataModule), \
                 patch.object(lightningTrain, "BartCaptionModel", TinyModel):
                lightningTrain.main()

            self.assertEqual(TinyDataModule.calls,
                             ["development", "validation", "evaluation"])
            self.assertEqual(TinyModel.evaluated_epochs, [0])
            self.assertEqual(len(list((root / "outputs").rglob("*val_spider*.ckpt"))), 2)


if __name__ == "__main__":
    unittest.main()
