"""Exercise managed experiments and split selection through real Lightning runs."""

import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import lightningTrain
import pytorch_lightning as pl
import torch
from torch.utils.data import DataLoader

from tools.experiments import CHECKPOINT_KEY, read_config, write_config


class TinyDataModule:
    calls = []

    def __init__(self, config):
        pass

    def loader(self, split):
        self.calls.append(split)
        return DataLoader(torch.tensor([1.0]), batch_size=1)

    def train_dataloader(self):
        return self.loader("development")

    def val_dataloader(self):
        return self.loader("validation")

    def test_dataloader(self):
        return self.loader("evaluation")


class TinyModel(pl.LightningModule):
    evaluated_epochs = []
    initial_training_steps = []
    configured_clip_norms = []

    def __init__(self, config):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.tensor(0.0))
        self.selected_epoch = None

    def on_train_start(self):
        self.initial_training_steps.append((self.global_step, self.weight.item()))
        self.configured_clip_norms.append(self.trainer.gradient_clip_val)

    def training_step(self, batch, batch_idx):
        return (self.weight - batch).square().mean()

    def validation_step(self, batch, batch_idx):
        self.log("val_spider", float(1 - self.current_epoch))

    def test_step(self, batch, batch_idx):
        self.evaluated_epochs.append(self.selected_epoch)
        self.log("eval_spider", 1.0)

    def on_save_checkpoint(self, checkpoint):
        checkpoint["selected_epoch"] = self.current_epoch
        checkpoint["selected_beam_size"] = 2

    def on_load_checkpoint(self, checkpoint):
        self.selected_epoch = checkpoint["selected_epoch"]

    def configure_optimizers(self):
        optimizer = torch.optim.AdamW(self.parameters(), lr=0.1)
        return {"optimizer": optimizer, "lr_scheduler": torch.optim.lr_scheduler.StepLR(optimizer, 1)}


class TrainingEntryTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.experiments = self.root / "outputs" / "experiments"
        self.config = self.root / "settings.yaml"
        self.config.write_text(
            "exp_name: same_label\nseed: 42\n"
            "audio_args: {sr: null}\n"
            "audio_encoder_args: {model_arch: dasheng}\n"
            "token_encoder_args: {}\ntext_decoder_args: {}\n"
            "data_args: {batch_size: 1, num_workers: 0}\n"
            "optim_args: {lr: 0.1, scheduler: {type: step, interval: epoch, step_size: 1, gamma: 0.1}}\n"
            "training: {epochs: 4, accelerator: cpu, devices: 1, early_stopping_patience: 1}\n",
            encoding="utf-8",
        )
        self.enterContext(patch.object(lightningTrain, "PROJECT_ROOT", self.root))
        self.enterContext(patch.object(lightningTrain, "Data_iter", TinyDataModule))
        self.enterContext(patch.object(lightningTrain, "BartCaptionModel", TinyModel))
        self.preflight = self.enterContext(patch.object(lightningTrain, "verify_caption_metrics"))
        TinyDataModule.calls.clear()
        TinyModel.evaluated_epochs.clear()
        TinyModel.initial_training_steps.clear()
        TinyModel.configured_clip_norms.clear()

    def launch(self, *args):
        with patch.object(sys, "argv", ["lightningTrain.py", *map(str, args)]):
            lightningTrain.main()

    def metadata(self, path):
        return json.loads(path.read_text(encoding="utf-8"))

    def test_identical_launches_and_warm_start_use_fresh_ids(self):
        new_args = ("--config", self.config, "--epochs", 1, "--skip-validation", "--exp-name", "../same")
        self.launch(*new_args)
        first, = self.experiments.iterdir()
        previous = first / "checkpoints" / "last.ckpt"
        self.launch(*new_args)
        self.launch(*new_args, "--init-weights", previous)
        runs = list(self.experiments.iterdir())
        self.assertEqual(len(runs), 3)
        self.assertEqual([step for step, _ in TinyModel.initial_training_steps], [0, 0, 0])
        self.assertGreater(TinyModel.initial_training_steps[-1][1], 0.0)
        for run in runs:
            config = read_config(run / "config.yaml")
            self.assertEqual(config["experiment_id"], run.name)
            self.assertEqual(config["exp_name"], "../same")
            self.assertEqual(config["training"]["epochs"], 1)
            self.assertEqual(config["training"]["accumulate_grad_batches"], 1)
            self.assertIsNone(config["training"]["gradient_clip_norm"])
            self.assertEqual(config["optim_args"]["scheduler"]["type"], "step")
            record = self.metadata(run / "metadata.json")
            self.assertEqual(record["optimizer"]["type"], "AdamW")
            self.assertEqual(record["scheduler"], config["optim_args"]["scheduler"])
            invocation, = (run / "logging").glob("*/metadata.json")
            invocation_record = self.metadata(invocation)
            self.assertEqual(invocation_record["optimizer"], record["optimizer"])
            self.assertEqual(invocation_record["scheduler"], record["scheduler"])
            self.assertTrue((run / "checkpoints" / "last.ckpt").is_file())
            self.assertTrue(list((run / "logging").rglob("config.yaml")))
            self.assertTrue((run / "evaluation").is_dir())
        self.preflight.assert_not_called()

    def test_invalid_optimizer_and_training_options_fail_before_experiment_creation(self):
        original = self.config.read_text(encoding="utf-8")
        invalid = (
            ('{lr: 0.1,', '{lr: -0.1,', "lr"),
            ('{lr: 0.1,', '{lr: 0.1, optimizer_name: sgd,', "AdamW"),
            ('{lr: 0.1,', '{lr: 0.1, betas: [0.9, 1.0],', "betas"),
            ('{epochs: 4,', '{epochs: 4, gradient_clip_norm: -1,', "gradient_clip_norm"),
            ('{epochs: 4,', '{epochs: 4, accumulate_grad_batches: 0,', "accumulate_grad_batches"),
        )
        for start, replacement, message in invalid:
            with self.subTest(option=message), self.assertRaisesRegex(ValueError, message):
                self.config.write_text(original.replace(start, replacement), encoding="utf-8")
                self.launch("--config", self.config, "--skip-validation")
        self.assertFalse(self.experiments.exists())

    def test_resume_rejects_changed_optimizer_settings(self):
        self.launch("--config", self.config, "--epochs", 1, "--skip-validation")
        experiment, = self.experiments.iterdir()
        checkpoint = experiment / "checkpoints" / "last.ckpt"
        alternate = self.root / "changed_settings.yaml"
        original = self.config.read_text(encoding="utf-8")
        alternate.write_text(original.replace("{lr: 0.1,", "{lr: 0.2,"), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "Cannot change optim_args"):
            self.launch("--checkpoint", checkpoint, "--config", alternate, "--epochs", 2,
                        "--skip-validation")
        self.assertEqual(len(list((experiment / "logging").iterdir())), 1)

    def test_legacy_clip_grad_is_only_activated_for_a_new_experiment(self):
        self.launch("--config", self.config, "--epochs", 1, "--skip-validation")
        original, = self.experiments.iterdir()
        checkpoint = original / "checkpoints" / "last.ckpt"
        legacy_optimizer = {
            "optimizer_name": "adamw", "lr": 0.1, "momentum": 0.9, "data_size": 1,
            "scheduler": "step", "scheduler_interval": "epoch",
            "warmup_epochs": 0, "warmup_steps": 6400, "step_size": 1, "gamma": 0.1,
            "min_lr": 0.0,
        }
        # Recreate the old run sidecar: clipping was written down but never applied.
        saved_config, = (original / "logging").glob("*/config.yaml")
        old_run = read_config(saved_config)
        old_run["optim_args"] = legacy_optimizer
        old_run["training"].pop("gradient_clip_norm")
        old_run["training"].pop("accumulate_grad_batches")
        old_run["training"].update(clip_grad=0.25, dropout=0.2)
        old_sidecar = saved_config.with_name("legacy.yaml")
        write_config(old_sidecar, old_run)
        old_sidecar.replace(saved_config)

        self.launch("--checkpoint", checkpoint, "--epochs", 2)
        self.assertEqual(TinyModel.initial_training_steps[-1][0], 1)
        resumed_checkpoint = torch.load(checkpoint, weights_only=False)
        self.assertEqual(resumed_checkpoint["lr_schedulers"][0]["last_epoch"], 2)
        metadata = [self.metadata(path) for path in (original / "logging").glob("*/metadata.json")]
        resumed, = (record for record in metadata if record["operation"] == "resume")
        self.assertIsNone(resumed["gradient_clip_norm"])

        new_config = read_config(self.config)
        new_config["optim_args"] = legacy_optimizer
        new_config["training"]["clip_grad"] = 0.25
        old_yaml = self.root / "legacy.yaml"
        write_config(old_yaml, new_config)
        self.launch("--config", old_yaml, "--epochs", 1, "--skip-validation")
        fresh, = (experiment for experiment in self.experiments.iterdir() if experiment != original)
        normalized = read_config(fresh / "config.yaml")
        self.assertEqual(normalized["training"]["gradient_clip_norm"], 0.25)
        self.assertNotIn("clip_grad", normalized["training"])
        self.assertNotIn("momentum", normalized["optim_args"])
        self.assertNotIn("optimizer_name", normalized["optim_args"])
        self.assertEqual(normalized["optim_args"]["scheduler"], resumed["scheduler"])
        self.assertEqual(TinyModel.configured_clip_norms, [None, None, 0.25])

    def test_selection_resume_and_repeated_standalone_runs_preserve_provenance(self):
        self.launch("--config", self.config)
        experiment, = self.experiments.iterdir()
        self.assertEqual(TinyDataModule.calls, ["development", "validation", "evaluation"])
        self.assertEqual(TinyModel.evaluated_epochs, [0])
        checkpoints = experiment / "checkpoints"
        last_path = checkpoints / "last.ckpt"
        last = torch.load(last_path, weights_only=False)
        self.assertEqual(last["epoch"], 1)  # Early stopping stopped a 4-epoch run after 2.
        self.assertEqual(last[CHECKPOINT_KEY]["experiment_id"], experiment.name)
        self.assertEqual(last["global_step"], 2)
        self.assertTrue(last["optimizer_states"][0]["state"])
        self.assertEqual(last["lr_schedulers"][0]["last_epoch"], 2)

        selection = self.metadata(checkpoints / "selection.json")
        best = experiment / selection["checkpoint"]
        self.assertEqual(selection["val_spider"], 1.0)
        with self.assertRaisesRegex(ValueError, "validation-selected checkpoint"):
            self.launch("--mode", "evaluate", "--checkpoint", last_path)
        self.launch("--checkpoint", last_path, "--epochs", 4, "--offline-loading", "preload")
        self.assertEqual(list(self.experiments.iterdir()), [experiment])
        self.assertEqual(TinyModel.initial_training_steps[-1][0], 2)
        self.assertEqual(self.metadata(checkpoints / "selection.json"), selection)
        self.assertEqual(len(list((experiment / "logging").iterdir())), 2)
        self.assertEqual(read_config(experiment / "config.yaml")["training"]["epochs"], 4)

        for mode in ("validate", "validate", "evaluate", "evaluate"):
            self.launch("--mode", mode, "--checkpoint", best)
        self.assertEqual(TinyDataModule.calls[-4:], ["validation", "validation", "evaluation", "evaluation"])
        self.assertEqual(TinyModel.evaluated_epochs, [0, 0, 0, 0])
        for stage, count in (("validation", 2), ("evaluation", 4)):
            invocations = list((experiment / stage).glob("*/metadata.json"))
            self.assertEqual(len(invocations), count)
            for invocation in invocations:
                record = self.metadata(invocation)
                self.assertEqual(record["experiment_id"], experiment.name)
                self.assertEqual(Path(record["source_checkpoint"]), best)
                self.assertTrue(list(invocation.parent.rglob("metrics.csv")))


if __name__ == "__main__":
    unittest.main()
