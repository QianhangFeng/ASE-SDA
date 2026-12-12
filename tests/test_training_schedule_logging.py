"""Focused schedule and Lightning CSV logging regression checks."""

import csv
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import patch

try:
    import pytorch_lightning as pl
    import torch
    from pytorch_lightning.loggers import CSVLogger
    from torch import nn
    from torch.utils.data import DataLoader, Dataset

    from models.new_bart_token_enc import BartCaptionModel
    from tools.schedulers import build_scheduler
except ModuleNotFoundError:
    torch = None


if torch is not None:
    class TinyCaptionDataset(Dataset):
        def __len__(self):
            return 3

        def __getitem__(self, index):
            return {"x": torch.tensor([float(index + 1)])}, "caption", f"{index}.wav"


    class TinyLogCaptioner(BartCaptionModel):
        def __init__(self):
            pl.LightningModule.__init__(self)
            self.weight = nn.Parameter(torch.tensor(1.0))
            self.token_encoder_type = "bart"
            self.config = {
                "training": {"epochs": 2},
                "optim_args": {
                    "scheduler": "step", "scheduler_interval": "epoch",
                    "warmup_epochs": 0, "step_size": 1, "gamma": 0.5,
                    "lr": 0.1, "betas": [0.9, 0.999], "eps": 1e-8,
                    "momentum": 0.9, "weight_decay": 0.0,
                    "optimizer_name": "sgd",
                },
            }
            self.validation_step_outputs = []
            self.test_step_outputs = []
            self.selected_beam_size = None

        def forward(self, audio_batch, captions):
            return (self.weight * audio_batch["x"]).square().mean()


@unittest.skipIf(torch is None, "Torch and Lightning caption dependencies are required")
class SchedulerTests(unittest.TestCase):
    @staticmethod
    def optimizer():
        first = nn.Parameter(torch.tensor(1.0))
        second = nn.Parameter(torch.tensor(1.0))
        return torch.optim.SGD([
            {"params": [first], "lr": 1.0},
            {"params": [second], "lr": 0.1},
        ])

    def test_cosine_warmup_and_group_floors(self):
        optimizer = self.optimizer()
        scheduler = build_scheduler(
            optimizer, {"scheduler": "cosine", "warmup_epochs": 2, "min_lr": 0.01},
            interval="epoch", total_iterations=8,
        )
        self.assertEqual([round(group["lr"], 6) for group in optimizer.param_groups],
                         [round(1 / 3, 6), round(0.1 / 3, 6)])
        for _ in range(2):
            optimizer.step()
            scheduler.step()
        self.assertEqual([round(group["lr"], 6) for group in optimizer.param_groups],
                         [1.0, 0.1])
        for _ in range(6):
            optimizer.step()
            scheduler.step()
        self.assertEqual([round(group["lr"], 6) for group in optimizer.param_groups],
                         [0.01, 0.01])

    def test_step_schedule_and_resume_state(self):
        options = {"scheduler": "step", "warmup_steps": 1,
                   "step_size": 2, "gamma": 0.5}
        optimizer = self.optimizer()
        scheduler = build_scheduler(optimizer, options, interval="step", total_iterations=7)
        self.assertEqual([group["lr"] for group in optimizer.param_groups], [0.5, 0.05])
        for _ in range(4):
            optimizer.step()
            scheduler.step()
        self.assertAlmostEqual(optimizer.param_groups[0]["lr"], 0.5)
        restored_optimizer = self.optimizer()
        restored_scheduler = build_scheduler(
            restored_optimizer, options, interval="step", total_iterations=7
        )
        restored_optimizer.load_state_dict(optimizer.state_dict())
        restored_scheduler.load_state_dict(scheduler.state_dict())
        for _ in range(2):
            optimizer.step()
            scheduler.step()
            restored_optimizer.step()
            restored_scheduler.step()
            self.assertEqual(
                [group["lr"] for group in optimizer.param_groups],
                [group["lr"] for group in restored_optimizer.param_groups],
            )

    def test_unknown_scheduler_fails(self):
        with self.assertRaisesRegex(ValueError, "Unsupported scheduler"):
            build_scheduler(self.optimizer(), {"scheduler": "unknown"},
                            interval="epoch", total_iterations=3)


@unittest.skipIf(torch is None, "Torch and Lightning caption dependencies are required")
class LoggingTests(unittest.TestCase):
    def test_evaluation_uses_beam_saved_from_validation(self):
        model = TinyLogCaptioner()
        with self.assertRaisesRegex(RuntimeError, "validation-selected beam size"):
            model.test_step(({}, [["a", "b", "c", "d", "e"]],
                             ["clip.wav"]), 0)
        scores = iter([0.2, 0.4, 0.9, 0.1])
        metrics = types.ModuleType("eval_metrics")
        metrics.evaluate_metrics = lambda predictions, refs: {
            "spider": {"score": next(scores)}
        }
        validation_output = {
            "pred_captions": [["beam2"], ["beam3"], ["beam4"]],
            "gt_captions": [["a", "b", "c", "d", "e"]],
            "names": ["clip.wav"], "beam_sizes": (2, 3, 4),
        }
        with (patch.dict(sys.modules, {"eval_metrics": metrics}),
              patch("models.new_bart_token_enc.decode_output",
                    side_effect=lambda predictions, refs, names: (predictions, refs)),
              patch.object(model, "log") as log,
              patch.object(model, "save_captions")):
            model._score_epoch([validation_output], "val")
            self.assertEqual(model.selected_beam_size, 4)
            checkpoint = {}
            model.on_save_checkpoint(checkpoint)
            restored = TinyLogCaptioner()
            restored.on_load_checkpoint(checkpoint)
            self.assertEqual(restored.selected_beam_size, 4)
            with (patch.object(restored, "encode_audio",
                               return_value=(torch.ones(1, 1, 1),
                                             torch.ones(1, 1, dtype=torch.bool))),
                  patch.object(restored, "forward_decoder",
                               return_value=torch.tensor(1.0)),
                  patch.object(restored, "generate", return_value=["beam4"]) as generate,
                  patch.object(restored, "log") as eval_log,
                  patch.object(restored, "save_captions")):
                restored.test_step(({}, [["a", "b", "c", "d", "e"]],
                                    ["clip.wav"]), 0)
                generate.assert_called_once()
                self.assertEqual(generate.call_args.kwargs["num_beams"], 4)
                restored.on_test_epoch_end()
                eval_spider = [call.kwargs["value"] for call in eval_log.call_args_list
                               if call.args[0] == "eval_spider"]
                self.assertEqual(eval_spider, [0.1])

    def test_step_epoch_loss_lr_and_counters_reach_csv(self):
        with tempfile.TemporaryDirectory() as directory:
            logger = CSVLogger(directory, name="tiny")
            trainer = pl.Trainer(
                max_epochs=2, accelerator="cpu", devices=1,
                logger=logger, log_every_n_steps=1,
                enable_checkpointing=False, enable_progress_bar=False,
                enable_model_summary=False, limit_val_batches=0,
            )
            trainer.fit(TinyLogCaptioner(),
                        train_dataloaders=DataLoader(TinyCaptionDataset(), batch_size=1))
            with Path(logger.log_dir, "metrics.csv").open(newline="") as stream:
                rows = list(csv.DictReader(stream))
            for key in ("train_loss_step", "train_loss_epoch", "lr/downstream",
                        "global_step", "epoch"):
                self.assertTrue(any(row.get(key) for row in rows), key)
            self.assertEqual(len([row for row in rows if row.get("train_loss_epoch")]), 2)
            self.assertEqual(len([row for row in rows if row.get("train_loss_step")]), 6)
            learning_rates = sorted({float(row["lr/downstream"]) for row in rows
                                     if row.get("lr/downstream")})
            self.assertEqual(len(learning_rates), 2)
            for observed, expected in zip(learning_rates, [0.05, 0.1]):
                self.assertAlmostEqual(observed, expected)


if __name__ == "__main__":
    unittest.main()
