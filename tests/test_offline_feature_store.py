"""Persistent offline cache identity, metadata, and precision contracts."""

import tempfile
import unittest
from pathlib import Path

try:
    import torch
    from models.consolidated_features import ConsolidatedFeatureStore
    from models.feature_cache import OfflineFeatureStore
except ModuleNotFoundError as exc:
    if exc.name not in {"torch", "transformers"}:
        raise
    torch = None


@unittest.skipIf(torch is None, "PyTorch is required")
class OfflineFeatureStoreTests(unittest.TestCase):
    def test_round_trip_never_requires_source_audio_and_checks_identity(self):
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "sample.wav"
            source.write_bytes(b"original audio bytes")
            store = OfflineFeatureStore(Path(directory) / "cache")
            raw = torch.arange(12, dtype=torch.float32).reshape(3, 4)
            windows = [{
                "first_token": 0, "num_tokens": 3, "time_patches": 1,
                "valid_time_patches": 1, "frequency_patches": 3,
            }]
            path = store.save(
                "beats", "evaluation", source, raw,
                {"windows": windows, "flatten_order": "time_major_frequency_minor"},
                "encoder-contract", dtype=torch.float16,
            )
            self.assertIn("beats", path.parts)
            self.assertIn("evaluation", path.parts)
            record = store.require("beats", "evaluation", source, "encoder-contract", 4)
            self.assertEqual(record["features"].dtype, torch.float16)
            torch.testing.assert_close(record["features"].float(), raw)
            self.assertEqual(record["metadata"]["windows"], windows)
            self.assertIsNone(store.load("beats", "evaluation", source, "other-contract"))
            self.assertIsNone(store.load("beats", "evaluation", source, "encoder-contract", 5))

            source.write_bytes(b"modified source audio bytes")
            self.assertIsNotNone(store.load("beats", "evaluation", source, "encoder-contract"))
            source.unlink()
            self.assertIsNotNone(store.require("beats", "evaluation", source, "encoder-contract"))

    def test_identity_does_not_depend_on_online_crop_or_available_checkpoint(self):
        config = {
            "audio_args": {"sr": None, "random_crop": False},
            "audio_encoder_args": {
                "model_arch": "beats", "checkpoint_path": "missing-checkpoint.pt",
            },
        }
        identity = OfflineFeatureStore.identity_from_config(config)
        config["audio_args"]["random_crop"] = True
        self.assertEqual(OfflineFeatureStore.identity_from_config(config), identity)

    def test_consolidated_round_trip_offsets_metadata_and_original_precision(self):
        cases = (
            ("clap", torch.float32, 8),
            ("dasheng", torch.float16, 1),
            ("beats", torch.bfloat16, 8),
        )
        for encoder, dtype, patches in cases:
            with self.subTest(encoder=encoder), tempfile.TemporaryDirectory() as directory:
                root = Path(directory)
                store = OfflineFeatureStore(root / "legacy")
                consolidated = ConsolidatedFeatureStore(root / "packed")
                paths = [root / "second.wav", root / "first.wav"]
                expected = []
                for index, source in enumerate(paths):
                    source.write_bytes(b"source")
                    raw = (torch.arange((index + 1) * patches * 3) / 31).reshape(-1, 3)
                    store.save(encoder, "development", source, raw, {
                        "windows": [{"frequency_patches": patches}],
                    }, "old-contract", dtype=dtype)
                    source.unlink()
                    expected.append(raw.to(dtype))
                output = consolidated.consolidate(
                    encoder, "development", paths, "contract", store, legacy_identity="old-contract",
                    verify_samples=2,
                )
                payload = torch.load(output, weights_only=True)
                self.assertEqual(payload["offsets"].tolist(), [0, patches, patches * 3])
                self.assertEqual(len(payload["audio_ids"]), 2)
                self.assertTrue(payload["features"].is_contiguous())
                self.assertEqual(payload["features"].dtype, dtype)
                for loading in ("mmap", "preload"):
                    packed = consolidated.open(encoder, "development", "contract", loading)
                    for index, source in enumerate(paths):
                        self.assertEqual(packed.index_for(source), index)
                        record = packed[index]
                        self.assertEqual(record["source_path"], str(source.resolve()))
                        self.assertEqual(record["legacy_identity"], "old-contract")
                        self.assertEqual(record["metadata"]["num_tokens"], len(expected[index]))
                        self.assertTrue(record["attention_mask"].all())
                        self.assertTrue(torch.equal(record["features"], expected[index]))
                    del record, packed
                with self.assertRaisesRegex(ValueError, "settings do not match"):
                    consolidated.open(encoder, "development", "old-contract")

    def test_consolidation_never_replaces_a_good_archive_with_a_corrupt_record(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "original.wav"
            source.write_bytes(b"source")
            store = OfflineFeatureStore(root / "legacy")
            output = ConsolidatedFeatureStore(root / "packed")
            record = store.save("dasheng", "validation", source, torch.ones(2, 4), {}, "contract")
            target = output.consolidate("dasheng", "validation", [source], "contract", store)
            initial = target.read_bytes()
            record.write_bytes(b"invalid torch archive")
            with self.assertRaisesRegex(ValueError, "Invalid offline feature archive"):
                output.consolidate("dasheng", "validation", [source], "contract", store)
            self.assertEqual(target.read_bytes(), initial)
            self.assertEqual(list(target.parent.iterdir()), [target])


if __name__ == "__main__":
    unittest.main()
