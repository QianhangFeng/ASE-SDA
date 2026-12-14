"""Focused schedule and Lightning CSV logging regression checks."""

import csv
import math
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import patch

try:
    import pytorch_lightning as pl
    import torch
    from pytorch_lightning.callbacks import ModelCheckpoint
    from pytorch_lightning.loggers import CSVLogger
    from torch import nn
    from torch.utils.data import DataLoader, Dataset

    from lightningTrain import trainer_options
    from models.new_bart_token_enc import BartCaptionModel
    from tools.schedulers import build_scheduler, normalize_scheduler
    from tools.training_config import resolve_optimizer
except ModuleNotFoundError:
    torch = None


if torch is not None:
    class TinyCaptionDataset(Dataset):
        def __len__(self):
            return 3

        def __getitem__(self, index):
            return {"x": torch.tensor([float(index + 1)])}, "caption", f"{index}.wav"


    class TinyLogCaptioner(BartCaptionModel):
        def __init__(self, scheduler=None, epochs=2):
            pl.LightningModule.__init__(self)
            self.weight = nn.Parameter(torch.tensor(1.0))
            self.qformer = nn.ParameterDict({"weight": nn.Parameter(torch.tensor(1.0))})
            self.token_encoder_type = "qformer"
            self.initial_step = None
            self.optimizer_lrs = []
            self.optimizer_grad_norms = []
            self.config = {
                "token_encoder_args": {"type": "qformer"},
                "training": {"epochs": epochs},
                "optim_args": {
                    "scheduler": scheduler or {
                        "type": "step", "interval": "epoch", "step_size": 1, "gamma": 0.5,
                    },
                    "lr": 0.1, "qformer_lr": 0.2, "betas": [0.9, 0.999], "eps": 1e-8,
                    "weight_decay": 0.0,
                },
            }
            self.validation_step_outputs = []
            self.test_step_outputs = []
            self.selected_beam_size = None

        def forward(self, audio_batch, captions):
            weights = (self.weight * self.qformer["weight"]).reshape(1, 1)
            return (audio_batch["x"] @ weights).square().mean() * 0.01

        def on_train_start(self):
            self.initial_step = self.global_step

        def on_before_optimizer_step(self, optimizer):
            self.optimizer_lrs.append([group["lr"] for group in optimizer.param_groups])
            grad_norm = torch.linalg.vector_norm(torch.stack([
                self.weight.grad, self.qformer["weight"].grad,
            ]))
            self.optimizer_grad_norms.append(grad_norm.item())


@unittest.skipIf(torch is None, "Torch and Lightning caption dependencies are required")
class SchedulerTests(unittest.TestCase):
    @staticmethod
    def optimizer():
        first = nn.Parameter(torch.tensor(1.0))
        second = nn.Parameter(torch.tensor(1.0))
        return torch.optim.AdamW([
            {"params": [first], "lr": 1.0},
            {"params": [second], "lr": 0.1},
        ])

    @staticmethod
    def rates(optimizer):
        return [group["lr"] for group in optimizer.param_groups]

    def assert_trajectory(self, options, interval, factors, planned_iterations=None):
        optimizer = self.optimizer()
        scheduler = build_scheduler(
            optimizer, {**options, "interval": interval}, interval=interval,
            total_iterations=planned_iterations or len(factors) - 1,
        )
        for position, factor in enumerate(factors):
            if position:
                optimizer.step()
                scheduler.step()
            with self.subTest(position=position):
                self.assertAlmostEqual(self.rates(optimizer)[0], factor)
                self.assertAlmostEqual(self.rates(optimizer)[1], 0.1 * factor)

    def test_constant_is_constant_even_when_updated_past_the_planned_duration(self):
        for interval in ("step", "epoch"):
            with self.subTest(interval=interval):
                self.assert_trajectory(
                    {"type": "constant", "warmup": {"enabled": False}}, interval, [1.0] * 6,
                    planned_iterations=3,
                )

    def test_custom_linear_warmup_then_constant(self):
        self.assert_trajectory(
            {"type": "constant",
             "warmup": {"enabled": True, "duration": 2, "start_factor": 0.2}},
            "step", [0.2, 0.6, 1.0, 1.0, 1.0],
        )

    def test_step_decay_with_and_without_warmup(self):
        options = {"type": "step", "step_size": 2, "gamma": 0.5}
        self.assert_trajectory(options, "epoch", [1.0, 1.0, 0.5, 0.5, 0.25])
        self.assert_trajectory(
            {**options, "warmup": {"enabled": True, "duration": 2, "start_factor": 0.25}},
            "step", [0.25, 0.625, 1.0, 1.0, 0.5, 0.5, 0.25],
        )

    def test_cosine_relative_floor_preserves_group_relationship(self):
        self.assert_trajectory(
            {"type": "cosine", "min_lr_factor": 0.2}, "step",
            [1.0, 0.2 + 0.4 * (1 + math.cos(math.pi / 4)),
             0.6, 0.2 + 0.4 * (1 + math.cos(3 * math.pi / 4)), 0.2],
        )

    def test_cosine_warmup_and_group_floors(self):
        optimizer = self.optimizer()
        scheduler = build_scheduler(
            optimizer, {"type": "cosine", "min_lr": 0.01,
                        "warmup": {"enabled": True, "duration": 2, "start_factor": 1 / 3}},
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
        options = {"type": "step", "interval": "step",
                   "warmup": {"enabled": True, "duration": 1, "start_factor": 0.5},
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

    def test_legacy_cosine_warmup_checkpoint_loads_into_the_migrated_schedule(self):
        optimizer = self.optimizer()
        original = torch.optim.lr_scheduler.SequentialLR(
            optimizer, schedulers=[
                torch.optim.lr_scheduler.LinearLR(optimizer, start_factor=1 / 3, total_iters=2),
                torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=6, eta_min=0.01),
            ], milestones=[2],
        )
        for _ in range(3):
            optimizer.step()
            original.step()

        normalized = resolve_optimizer({
            "optimizer_name": "adamw", "lr": 0.1, "qformer_lr": 1.0,
            "scheduler": "cosine", "scheduler_interval": "epoch", "min_lr": 0.01,
            "warmup_epochs": 2, "warmup_steps": 6400,
        })["scheduler"]
        self.assertEqual(normalized["warmup"], {"enabled": True, "duration": 2, "start_factor": 1 / 3})
        resumed_optimizer = self.optimizer()
        resumed = build_scheduler(resumed_optimizer, normalized, interval="epoch", total_iterations=8)
        resumed_optimizer.load_state_dict(optimizer.state_dict())
        resumed.load_state_dict(original.state_dict())
        for _ in range(5):
            self.assertEqual(self.rates(resumed_optimizer), self.rates(optimizer))
            optimizer.step()
            original.step()
            resumed_optimizer.step()
            resumed.step()
        self.assertEqual(self.rates(resumed_optimizer), [0.01, 0.01])

    def test_invalid_scheduler_configuration(self):
        cases = (
            ({"type": "unknown"}, "type"),
            ({"interval": "batch"}, "interval"),
            ({"type": "constant", "gamma": 0.1}, "gamma"),
            ({"type": "cosine", "min_lr": 0.01, "min_lr_factor": 0.2}, "min_lr"),
            ({"type": "cosine", "min_lr_factor": 1.1}, "min_lr_factor"),
            ({"type": "step", "gamma": 0}, "gamma"),
            ({"type": "step", "step_size": True}, "step_size"),
            ({"warmup": {"enabled": "yes"}}, "enabled"),
            ({"warmup": {"enabled": True, "duration": -1}}, "duration"),
            ({"warmup": {"enabled": True, "duration": 2, "start_factor": 1.2}}, "start_factor"),
        )
        for options, message in cases:
            with self.subTest(options=options), self.assertRaisesRegex(ValueError, message):
                normalize_scheduler(options)

    def test_warmup_must_leave_time_for_the_main_schedule(self):
        with self.assertRaisesRegex(ValueError, "duration"):
            build_scheduler(
                self.optimizer(), {"type": "cosine",
                                   "warmup": {"enabled": True, "duration": 4, "start_factor": 0.25}},
                interval="epoch", total_iterations=4,
            )


@unittest.skipIf(torch is None, "Torch and Lightning caption dependencies are required")
class TrainerScheduleTests(unittest.TestCase):
    def trainer(self, epochs, directory, callbacks=None, **training_overrides):
        training = {
            "accelerator": "cpu", "devices": 1, "precision": "32-true",
            "limit_train_batches": 1.0, "limit_val_batches": 0,
            "limit_test_batches": 0, "accumulate_grad_batches": 2, "gradient_clip_norm": None,
            **training_overrides,
        }
        options = trainer_options(training, directory, fitting=True)
        return pl.Trainer(
            **{**options, "logger": False}, max_epochs=epochs, callbacks=callbacks,
            enable_checkpointing=callbacks is not None,
            enable_progress_bar=False, enable_model_summary=False,
        )

    def test_step_cosine_counts_accumulated_updates_and_partial_final_batch(self):
        with tempfile.TemporaryDirectory() as directory:
            trainer = self.trainer(2, directory)
            model = TinyLogCaptioner({"type": "cosine", "interval": "step"})
            trainer.fit(model, train_dataloaders=DataLoader(TinyCaptionDataset(), batch_size=1))

        self.assertEqual(trainer.global_step, 4)
        self.assertEqual(len(model.optimizer_lrs), 4)
        for index, (qformer_rate, downstream_rate) in enumerate(model.optimizer_lrs):
            factor = (1 + math.cos(math.pi * index / 4)) / 2
            self.assertAlmostEqual(qformer_rate, 0.2 * factor)
            self.assertAlmostEqual(downstream_rate, 0.1 * factor)
        for group in trainer.optimizers[0].param_groups:
            self.assertAlmostEqual(group["lr"], 0.0)

    def test_no_optimizer_update_does_not_advance_a_step_scheduler(self):
        model = TinyLogCaptioner({"type": "step", "interval": "step", "step_size": 1, "gamma": 0.5})
        with patch.object(TinyLogCaptioner, "trainer", types.SimpleNamespace(estimated_stepping_batches=4)):
            configured = model.configure_optimizers()
        optimizer = configured["optimizer"]
        scheduler = configured["lr_scheduler"]["scheduler"]
        model.lr_scheduler_step(scheduler, None)
        self.assertEqual(scheduler.last_epoch, 0)
        model.weight.grad = torch.ones_like(model.weight)
        optimizer.step()
        model.lr_scheduler_step(scheduler, None)
        self.assertEqual(scheduler.last_epoch, 1)
        model.lr_scheduler_step(scheduler, None)
        self.assertEqual(scheduler.last_epoch, 1)

    def assert_clip_norm(self, clip_norm, precision, accelerator):
        with tempfile.TemporaryDirectory() as directory:
            trainer = self.trainer(
                1, directory, limit_train_batches=2, gradient_clip_norm=clip_norm,
                accelerator=accelerator, precision=precision,
            )
            model = TinyLogCaptioner(epochs=1)
            trainer.fit(model, train_dataloaders=DataLoader(TinyCaptionDataset(), batch_size=1))

        # The first AdamW moment is (1 - beta1) times the actual gradient used.
        optimizer = trainer.optimizers[0]
        effective_grads = [
            optimizer.state[p]["exp_avg"].item() / (1 - group["betas"][0])
            for group in optimizer.param_groups for p in group["params"]
        ]
        self.assertEqual(trainer.global_step, 1)
        unclipped_norm, = model.optimizer_grad_norms
        self.assertGreater(unclipped_norm, 0.025)
        self.assertAlmostEqual(math.hypot(*effective_grads), clip_norm or unclipped_norm, places=5)

    def test_norm_clipping_is_optional_and_runs_after_accumulation(self):
        for clip_norm in (0.025, None):
            with self.subTest(clip_norm=clip_norm):
                self.assert_clip_norm(clip_norm, "32-true", "cpu")

    def test_norm_clipping_with_cuda_mixed_precision(self):
        if not torch.cuda.is_available():
            self.skipTest("CUDA is unavailable")
        self.assert_clip_norm(0.025, "16-mixed", "gpu")

    def test_cuda_amp_overflow_does_not_advance_step_schedule(self):
        if not torch.cuda.is_available():
            self.skipTest("CUDA is unavailable")
        model = TinyLogCaptioner(
            {"type": "step", "interval": "step", "step_size": 1, "gamma": 0.5}, epochs=1,
        )
        original_forward = model.forward
        scales = iter([float("inf"), 1.0, 1.0])

        def overflow_once(batch, captions):
            return original_forward(batch, captions) * next(scales)

        with tempfile.TemporaryDirectory() as directory:
            trainer = self.trainer(
                1, directory, accumulate_grad_batches=1, accelerator="gpu", precision="16-mixed",
            )
            with patch.object(model, "forward", side_effect=overflow_once):
                trainer.fit(model, train_dataloaders=DataLoader(TinyCaptionDataset(), batch_size=1))

        self.assertEqual(model.optimizer_lrs, [[0.2, 0.1], [0.2, 0.1], [0.1, 0.05]])
        self.assertEqual(trainer.lr_scheduler_configs[0].scheduler.last_epoch, 2)
        self.assertEqual(trainer.optimizers[0].state[model.weight]["step"].item(), 2)

    def test_lightning_resume_reproduces_optimizer_scheduler_and_progress(self):
        schedule = {"type": "step", "interval": "step", "step_size": 1, "gamma": 0.5,
                    "warmup": {"enabled": True, "duration": 2, "start_factor": 0.5}}
        with tempfile.TemporaryDirectory() as directory:
            checkpoints = ModelCheckpoint(dirpath=directory, save_top_k=-1)
            reference = TinyLogCaptioner(schedule, epochs=3)
            trainer = self.trainer(3, directory, callbacks=[checkpoints])
            loader = DataLoader(TinyCaptionDataset(), batch_size=1)
            trainer.fit(reference, train_dataloaders=loader)

            starting_point = Path(directory, "epoch=0-step=2.ckpt")
            resumed = TinyLogCaptioner(schedule, epochs=3)
            continuation = self.trainer(3, directory)
            continuation.fit(resumed, train_dataloaders=loader, ckpt_path=starting_point)

        self.assertEqual(resumed.initial_step, 2)
        self.assertEqual(continuation.global_step, trainer.global_step)
        self.assertEqual(resumed.optimizer_lrs, reference.optimizer_lrs[2:])
        self.assertEqual(continuation.lr_scheduler_configs[0].scheduler.state_dict(),
                         trainer.lr_scheduler_configs[0].scheduler.state_dict())
        torch.testing.assert_close(reference.state_dict(), resumed.state_dict())
        actual_optimizer = continuation.optimizers[0].state_dict()
        expected_optimizer = trainer.optimizers[0].state_dict()
        self.assertEqual(actual_optimizer["param_groups"], expected_optimizer["param_groups"])
        torch.testing.assert_close(actual_optimizer["state"], expected_optimizer["state"])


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
            for key in ("train_loss_step", "train_loss_epoch", "lr/downstream", "lr/qformer",
                        "global_step", "epoch"):
                self.assertTrue(any(row.get(key) for row in rows), key)
            self.assertEqual(len([row for row in rows if row.get("train_loss_epoch")]), 2)
            self.assertEqual(len([row for row in rows if row.get("train_loss_step")]), 6)
            for observed, expected in zip(
                [float(row["lr/qformer"]) for row in rows if row.get("lr/qformer")],
                [0.2] * 3 + [0.1] * 3, strict=True,
            ):
                self.assertAlmostEqual(observed, expected)
            for observed, expected in zip(
                [float(row["lr/downstream"]) for row in rows if row.get("lr/downstream")],
                [0.1] * 3 + [0.05] * 3, strict=True,
            ):
                self.assertAlmostEqual(observed, expected)


if __name__ == "__main__":
    unittest.main()
