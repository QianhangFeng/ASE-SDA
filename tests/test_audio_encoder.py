"""Offline tests for batched, variable-length audio encoding and feature caching."""

import tempfile
import unittest

from models.encoder_specs import ENCODER_SPECS, resolve_audio_args


class SampleRateTests(unittest.TestCase):
    def test_each_backend_selects_its_required_rate(self):
        for name, spec in ENCODER_SPECS.items():
            config = {"audio_args": {"sr": None}, "audio_encoder_args": {"model_arch": name}}
            with self.subTest(encoder=name):
                self.assertEqual(resolve_audio_args(config)["sr"], spec["sample_rate"])
                self.assertIsNone(config["audio_args"]["sr"])

    def test_incompatible_rate_is_rejected(self):
        config = {"audio_args": {"sr": 32000}, "audio_encoder_args": {"model_arch": "clap"}}
        with self.assertRaisesRegex(ValueError, "48000 Hz"):
            resolve_audio_args(config)


try:
    import torch
    from torch import nn
    from torch.nn import functional as F

    from data_handling.audio_preprocessing import AudioCollator
    from models.audio_encoder import AudioEncoderModel
    from models.audio_encoder_config import AudioEncoderConfig
    from models.feature_cache import FeatureCache
except ModuleNotFoundError as exc:
    if exc.name not in {"torch", "transformers"}:
        raise
    torch = None


if torch is not None:
    class FakePreprocessor:
        arch = "dasheng"
        fingerprint = "fake-mel-v1"
        window_size = 4

        def prepare(self, waveform):
            windows = []
            for piece in waveform.split(self.window_size):
                padded = F.pad(piece, (0, self.window_size - piece.numel()))
                windows.append(({"input_values": padded}, piece.numel()))
            return windows


    class RecordingBackend(nn.Module):
        feature_dim = 2

        def __init__(self, scale=1.0):
            super().__init__()
            self.scale = nn.Parameter(torch.tensor(scale))
            self.batch_sizes = []

        def forward(self, inputs, valid_units, window_size):
            values = inputs["input_values"]
            if values.shape[1] != window_size:
                raise AssertionError("The fake backend received an invalid window width.")
            self.batch_sizes.append(values.shape[0])
            lengths = [min(2, n) for n in valid_units]
            first = values[:, 0]
            second = torch.where(
                torch.tensor(valid_units, device=values.device) > 1,
                values[:, 1],
                torch.full_like(first, 999.0),
            )
            tokens = torch.stack((first, second), dim=1) * self.scale
            features = torch.stack((tokens, tokens + 0.25), dim=-1)
            return features, lengths


@unittest.skipIf(torch is None, "PyTorch and Transformers are required for tensor tests")
class EncoderContractTests(unittest.TestCase):
    def setUp(self):
        self.collator = AudioCollator({}, preprocessor=FakePreprocessor())

    def make_batch(self, *waveforms):
        examples = [
            (list(waveform), f"caption {index}", f"clip-{index}.wav", len(waveform))
            for index, waveform in enumerate(waveforms)
        ]
        audio_batch, captions, names = self.collator(examples)
        self.assertEqual(len(captions), len(waveforms))
        self.assertEqual(len(names), len(waveforms))
        return audio_batch

    def make_model(self, backend, **kwargs):
        config = AudioEncoderConfig(
            model_arch="dasheng", hidden_size=kwargs.pop("hidden_size", 2),
            backbone_batch_size=kwargs.pop("backbone_batch_size", 4), **kwargs,
        )
        return AudioEncoderModel(config, backend=backend)

    def test_mixed_lengths_use_batched_windows_and_preserve_order(self):
        batch = self.make_batch(
            [1, 2, 3, 4, 5],
            [10, 11, 12, 13],
            [20, 21, 22, 23, 24, 25, 26, 27, 28],
        )
        backend = RecordingBackend()
        model = self.make_model(backend, freeze=False)
        features, mask = model(batch)

        self.assertEqual(batch["owners"], [0, 0, 1, 2, 2, 2])
        self.assertEqual(batch["valid_units"], [4, 1, 4, 4, 4, 1])
        self.assertEqual(backend.batch_sizes, [4, 2])
        self.assertEqual(tuple(features.shape), (3, 5, 2))
        torch.testing.assert_close(mask.sum(1), torch.tensor([3, 2, 5]))
        self.assertEqual(mask.dtype, torch.bool)
        torch.testing.assert_close(features[0, :3, 0], torch.tensor([1.0, 2.0, 5.0]))
        torch.testing.assert_close(features[1, :2, 0], torch.tensor([10.0, 11.0]))
        torch.testing.assert_close(
            features[2, :, 0], torch.tensor([20.0, 21.0, 24.0, 25.0, 28.0])
        )
        self.assertTrue(torch.all(features.masked_select(~mask.unsqueeze(-1)) == 0))
        self.assertFalse(torch.any(features == 999))

    def test_padding_does_not_change_valid_tokens(self):
        backend = RecordingBackend()
        model = self.make_model(backend, freeze=False).eval()
        solo, solo_mask = model(self.make_batch([1, 2, 3, 4, 5]))
        mixed, mixed_mask = model(self.make_batch([1, 2, 3, 4, 5], range(20, 29)))

        torch.testing.assert_close(solo_mask, mixed_mask[:1, :solo_mask.shape[1]])
        torch.testing.assert_close(solo[0, solo_mask[0]], mixed[0, mixed_mask[0]])
        self.assertTrue(torch.all(mixed[0, ~mixed_mask[0]] == 0))

    def test_duplicate_captions_share_one_backbone_encoding(self):
        batch = self.make_batch([1, 2, 3, 4, 5], [1, 2, 3, 4, 5])
        self.assertEqual(batch["owners"], [0, 0])
        self.assertEqual(batch["sample_keys"][0], batch["sample_keys"][1])
        backend = RecordingBackend()
        features, mask = self.make_model(backend, freeze=False)(batch)

        self.assertEqual(backend.batch_sizes, [2])
        torch.testing.assert_close(features[0], features[1])
        torch.testing.assert_close(mask[0], mask[1])

    def test_frozen_and_trainable_backbone_gradients(self):
        batch = self.make_batch([1, 2, 3, 4, 5], [10, 11, 12, 13])
        for frozen in (True, False):
            with self.subTest(frozen=frozen):
                backend = RecordingBackend()
                model = self.make_model(backend, hidden_size=3, freeze=frozen).train()
                features, mask = model(batch)
                features[mask].square().sum().backward()

                self.assertEqual(backend.training, not frozen)
                if frozen:
                    self.assertIsNone(backend.scale.grad)
                else:
                    self.assertIsNotNone(backend.scale.grad)
                    self.assertGreater(backend.scale.grad.abs().item(), 0)
                self.assertIsNotNone(model.projection.weight.grad)
                self.assertGreater(model.projection.weight.grad.abs().sum().item(), 0)

    def test_persistent_cache_stores_raw_features_and_invalidates_identity(self):
        batch = self.make_batch([1, 2, 3, 4, 5])
        with tempfile.TemporaryDirectory() as directory:
            backend = RecordingBackend()
            model = self.make_model(
                backend, hidden_size=3, freeze=True, cache_dir=directory
            )
            original, original_mask = model(batch)
            self.assertEqual(backend.batch_sizes, [2])

            cache = FeatureCache(directory)
            raw = cache.load(
                model._backbone_digest, batch["preprocess_fingerprint"],
                batch["sample_keys"][0],
            )
            self.assertIsNotNone(raw)
            self.assertEqual(tuple(raw.shape), (3, backend.feature_dim))

            with torch.no_grad():
                model.projection.weight.add_(1)
            changed, changed_mask = model(batch)
            self.assertEqual(backend.batch_sizes, [2])
            self.assertFalse(torch.allclose(original, changed))
            torch.testing.assert_close(original_mask, changed_mask)

            second_backend = RecordingBackend()
            second_model = self.make_model(
                second_backend, hidden_size=3, freeze=True, cache_dir=directory
            )
            second_model.projection.load_state_dict(model.projection.state_dict())
            reused, reused_mask = second_model(batch)
            self.assertEqual(second_backend.batch_sizes, [])
            torch.testing.assert_close(reused, changed)
            torch.testing.assert_close(reused_mask, changed_mask)

            new_preprocessing = dict(batch, preprocess_fingerprint="fake-mel-v2")
            second_model(new_preprocessing)
            self.assertEqual(second_backend.batch_sizes, [2])

            new_audio = self.make_batch([6, 7, 8, 9, 10])
            second_model(new_audio)
            self.assertEqual(second_backend.batch_sizes, [2, 2])

            changed_weights = RecordingBackend(scale=2.0)
            third_model = self.make_model(
                changed_weights, hidden_size=3, freeze=True, cache_dir=directory
            )
            third_model(batch)
            self.assertEqual(changed_weights.batch_sizes, [2])
            self.assertNotEqual(model._backbone_digest, third_model._backbone_digest)

    def test_cache_is_disabled_for_fine_tuning_and_random_crop(self):
        batch = self.make_batch([1, 2, 3, 4])
        with tempfile.TemporaryDirectory() as directory:
            backend = RecordingBackend()
            trainable = self.make_model(backend, freeze=False, cache_dir=directory)
            self.assertIsNone(trainable.cache)
            trainable(batch)
            trainable(batch)
            self.assertEqual(backend.batch_sizes, [1, 1])

            cropped = self.make_model(
                RecordingBackend(), freeze=True, cache_dir=directory,
                audio_args={"random_crop": True},
            )
            self.assertIsNone(cropped.cache)

    def test_backbone_rejects_invalid_token_lengths(self):
        class InvalidLengthBackend(RecordingBackend):
            def forward(self, inputs, valid_units, window_size):
                features, lengths = super().forward(inputs, valid_units, window_size)
                return features, [features.shape[1] + 1 for _ in lengths]

        model = self.make_model(InvalidLengthBackend(), freeze=False)
        with self.assertRaisesRegex(ValueError, "token length"):
            model(self.make_batch([1, 2, 3, 4]))


if __name__ == "__main__":
    unittest.main()
