"""Clotho locations must not depend on the process working directory."""

import csv
import os
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import torch

from data_handling.data_paths import resolve_clotho_paths
from data_handling.caption_dataset import AudioCaptionDataset


class DataPathTests(unittest.TestCase):
    def test_relative_paths_use_project_root_and_absolute_paths_stay_absolute(self):
        with TemporaryDirectory() as project, TemporaryDirectory() as elsewhere:
            project_root = Path(project)
            absolute_csv = Path(elsewhere) / "evaluation.csv"
            original_cwd = Path.cwd()
            try:
                os.chdir(elsewhere)
                result = resolve_clotho_paths({
                    "train_clotho_wav_path": "data/clotho/development",
                    "test_clotho_csv_path": str(absolute_csv),
                    "sr": 16000,
                }, project_root=project_root)
            finally:
                os.chdir(original_cwd)

            self.assertEqual(
                Path(result["train_clotho_wav_path"]),
                project_root / "data" / "clotho" / "development",
            )
            self.assertEqual(Path(result["test_clotho_csv_path"]), absolute_csv)
            self.assertEqual(result["sr"], 16000)

    def test_dataset_reports_filename_after_resolving_absolute_wav_path(self):
        with TemporaryDirectory() as project:
            root = Path(project)
            wav_dir = root / "development"
            wav_dir.mkdir()
            (wav_dir / "clip.wav").touch()
            csv_path = root / "captions.csv"
            with csv_path.open("w", newline="") as stream:
                writer = csv.writer(stream)
                writer.writerow(["file_name", *(f"caption_{i}" for i in range(1, 6))])
                writer.writerow(["clip.wav", *(["a sound"] * 5)])

            config = {
                "sr": 16000,
                "train_clotho_wav_path": str(wav_dir),
                "train_clotho_csv_path": str(csv_path),
            }
            with patch("data_handling.caption_dataset.resample", return_value=torch.ones(8)):
                dataset = AudioCaptionDataset(config, "Clotho", split="train")
                _, _, name, _ = dataset[0]
            self.assertEqual(name, "clip.wav")


if __name__ == "__main__":
    unittest.main()
