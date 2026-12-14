"""Audited cache upgrades preserve tensors and fail closed on unknown provenance."""

from pathlib import Path
import tempfile
import unittest

import torch

from models.consolidated_features import ConsolidatedFeatureStore, _check_archive
from models.feature_cache import OfflineFeatureStore
from tools.migrate_audio_features import (
    HISTORICAL_DIGESTS, _historical_identity, migrate_split,
)


class AuditedArchiveMigrationTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        root = Path(directory.name)
        self.original = ConsolidatedFeatureStore(root / "original")
        self.destination = ConsolidatedFeatureStore(root / "pinned")
        self.stages = OfflineFeatureStore(root / "stages")
        self.audio = root / "clip.wav"
        self.encoder = "clap"
        self.split = "validation"
        config = {"audio_args": {"sr": None}, "audio_encoder_args": {"model_arch": self.encoder}}
        self.extraction = OfflineFeatureStore.extraction_settings(config)
        self.identity = OfflineFeatureStore.identity_from_config(config)
        self.historical = _historical_identity(self.extraction)
        self.features = torch.arange(8 * 768, dtype=torch.float32).reshape(8, 768)

    def populate(self, *, authentic=True, first_token=0):
        self.audio.write_bytes(b"not needed for migration")
        backbone, preprocessing = HISTORICAL_DIGESTS[self.encoder]
        metadata = {
            "encoder": "clap",
            "feature_dim": 768,
            "window_size": 480000,
            "flatten_order": "time_major_frequency_minor",
            "windows": [{
                "window_index": 0, "first_token": first_token, "num_tokens": 8,
                "frequency_patches": 8, "time_patches": 8,
                "valid_time_patches": 1, "valid_units": 50000, "patch_size": None,
            }],
            "backbone_digest": backbone if authentic else "different backbone",
            "preprocess_fingerprint": preprocessing,
            "waveform_sha256": "1" * 64,
        }
        stage = self.stages.save(
            self.encoder, self.split, self.audio, self.features, metadata, self.historical,
        )
        archive = self.original.consolidate(
            self.encoder, self.split, [self.audio], self.historical, self.stages,
        )
        self.audio.unlink()
        stage.unlink()
        return archive

    def migrate(self, paths=None):
        return migrate_split(
            self.original, self.destination, self.encoder, self.split,
            [self.audio] if paths is None else paths, self.identity, self.extraction,
        )

    def test_preserves_tensors_and_evidence_without_wav_or_stages(self):
        archive = self.populate()
        original_bytes = archive.read_bytes()
        target, digest = self.migrate()
        self.assertEqual(archive.read_bytes(), original_bytes)
        _check_archive(target)
        source = self.original.open(self.encoder, self.split, self.historical)
        packed = self.destination.open(self.encoder, self.split, self.identity)
        self.assertEqual(packed.index_for(self.audio), 0)
        self.assertTrue(torch.equal(packed[0]["features"], self.features))
        self.assertTrue(torch.equal(packed[0]["attention_mask"], source[0]["attention_mask"]))
        self.assertEqual(packed[0]["metadata"], source[0]["metadata"])
        migration = packed._payload["migration"]
        self.assertEqual(migration["source_identity"], self.historical)
        self.assertEqual(migration["source_generation"], source._generation)
        self.assertEqual(migration["compatible_extraction"], self.extraction)
        self.assertEqual(migration["features_sha256"], digest)
        del source, packed
        with self.assertRaises(FileExistsError):
            self.migrate()
        self.assertEqual(list(target.parent.iterdir()), [target])

    def test_rejects_matching_identity_with_unknown_backbone_digest(self):
        self.populate(authentic=False)
        with self.assertRaisesRegex(ValueError, "unauthenticated historical record"):
            self.migrate()
        self.assertFalse(self.destination.path_for(self.encoder, self.split).exists())

    def test_rejects_bad_coverage_and_corruption(self):
        archive = self.populate()
        with self.assertRaisesRegex(ValueError, "audio IDs do not match"):
            self.migrate([self.audio.with_name("missing.wav")])
        archive.write_bytes(b"invalid ZIP")
        with self.assertRaisesRegex(ValueError, "Invalid offline feature archive"):
            self.migrate()
        self.assertFalse(self.destination.path_for(self.encoder, self.split).exists())

    def test_rejects_inconsistent_window_offsets(self):
        self.populate(first_token=1)
        with self.assertRaisesRegex(ValueError, "invalid historical window geometry"):
            self.migrate()
        self.assertFalse(self.destination.path_for(self.encoder, self.split).exists())


if __name__ == "__main__":
    unittest.main()
