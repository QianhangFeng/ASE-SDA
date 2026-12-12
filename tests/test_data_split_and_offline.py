"""Clotho split isolation and WAV-independent offline data loading."""

import csv
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch

from data_handling.captionmodule import Data_iter
from models.feature_cache import OfflineFeatureStore


class DataSplitAndOfflineTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.cache_root = self.root / "cache"
        self.blacklist = self.root / "blacklist.json"
        self.blacklist.write_text("[]")
        self.paths = {}
        for split in ("development", "validation", "evaluation"):
            audio_dir = self.root / split
            audio_dir.mkdir()
            wav = audio_dir / f"{split}.wav"
            wav.write_bytes(b"source bytes")
            captions = self.root / f"{split}.csv"
            with captions.open("w", newline="") as stream:
                writer = csv.writer(stream)
                writer.writerow(["file_name", *(f"caption_{i}" for i in range(1, 6))])
                writer.writerow([wav.name, *(f"{split} caption {i}" for i in range(1, 6))])
            self.paths[split] = (wav, captions)

    def config(self, arch):
        return {
            "audio_args": {
                "sr": None,
                "random_crop": False,
                "train_clotho_wav_path": str(self.paths["development"][0].parent),
                "val_clotho_wav_path": str(self.paths["validation"][0].parent),
                "test_clotho_wav_path": str(self.paths["evaluation"][0].parent),
                "train_clotho_csv_path": str(self.paths["development"][1]),
                "val_clotho_csv_path": str(self.paths["validation"][1]),
                "test_clotho_csv_path": str(self.paths["evaluation"][1]),
            },
            "audio_encoder_args": {
                "model_arch": arch,
                "feature_mode": "offline",
                "freeze": True,
                "offline_cache_root": str(self.cache_root),
            },
            "data_args": {
                "fn_train": True,
                "batch_size": 1,
                "val_batch_size": 1,
                "num_workers": 0,
                "use_spec": True,
                "blacklist_path": str(self.blacklist),
            },
        }

    def populate_cache(self, config):
        store = OfflineFeatureStore(self.cache_root)
        identity = store.identity_from_config(config)
        for split, (wav, _) in self.paths.items():
            store.save(
                config["audio_encoder_args"]["model_arch"], split, wav,
                torch.ones(3, 4), {"windows": [{"frequency_patches": 1}]}, identity,
            )

    def test_split_loaders_use_only_their_own_captions_and_cache(self):
        for arch in ("dasheng", "clap", "beats"):
            with self.subTest(arch=arch):
                config = self.config(arch)
                self.populate_cache(config)
                config["audio_args"]["random_crop"] = True
                module = Data_iter(config)
                self.assertIsNone(module.train_collator.spec_extractor)
                train = module.train_dataloader()
                validation = module.val_dataloader()
                evaluation = module.test_dataloader()
                self.assertEqual(len(train.dataset), 5)
                self.assertEqual(len(validation.dataset), 1)
                self.assertEqual(len(evaluation.dataset), 1)
                self.assertEqual(set(train.dataset.splits), {"development"})
                self.assertEqual(set(validation.dataset.splits), {"validation"})
                self.assertEqual(set(evaluation.dataset.splits), {"evaluation"})
                for wav, _ in self.paths.values():
                    wav.unlink()
                with (
                    patch("data_handling.caption_dataset.resample",
                          side_effect=AssertionError("WAV decoded")),
                    patch("data_handling.captionmodule.resample",
                          side_effect=AssertionError("WAV decoded")),
                    patch("data_handling.audio_preprocessing.SpecExtractor",
                          side_effect=AssertionError("spectrogram created")),
                ):
                    train_batch = next(iter(train))
                    val_batch = next(iter(validation))
                    eval_batch = next(iter(evaluation))
                self.assertIn("development", train_batch[1][0])
                self.assertEqual(len(val_batch[1][0]), 5)
                self.assertIn("validation", val_batch[1][0][0])
                self.assertEqual(len(eval_batch[1][0]), 5)
                self.assertIn("evaluation", eval_batch[1][0][0])
                for batch in (train_batch, val_batch, eval_batch):
                    self.assertNotIn("specs", batch[0])
                    self.assertNotIn("waveform", batch[0])
                for split, (wav, _) in self.paths.items():
                    wav.write_bytes(b"source bytes")

    def test_missing_offline_cache_raises_instead_of_encoding(self):
        config = self.config("dasheng")
        self.populate_cache(config)
        module = Data_iter(config)
        validation = module.val_dataloader()
        cache_path = module.store.path_for("dasheng", "validation", self.paths["validation"][0])
        cache_path.unlink()
        with self.assertRaisesRegex(FileNotFoundError, "offline dasheng cache"):
            next(iter(validation))

    def test_online_loader_paths_are_split_isolated(self):
        config = self.config("dasheng")
        config["audio_encoder_args"]["feature_mode"] = "online"
        module = Data_iter(config)
        loaders = (
            (module.train_dataloader(), "development", 5),
            (module.val_dataloader(), "validation", 1),
            (module.test_dataloader(), "evaluation", 1),
        )
        for loader, split, count in loaders:
            self.assertEqual(len(loader.dataset), count)
            self.assertEqual({Path(path).parent.name for path in loader.dataset.wav_paths},
                             {split})


if __name__ == "__main__":
    unittest.main()
