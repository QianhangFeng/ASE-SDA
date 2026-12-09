"""Offline contract checks; pretrained weights are deliberately not downloaded."""

import unittest
from types import SimpleNamespace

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
except ModuleNotFoundError as exc:
    if exc.name != "torch":
        raise
    torch = None

if torch is not None:
    from models.audio_encoder import AudioEncoderModel, _windowed_features
    from models.audio_encoder_config import AudioEncoderConfig


@unittest.skipIf(torch is None, "torch and transformers are needed for encoder tensor tests")
class EncoderContractTests(unittest.TestCase):
    def test_shape_and_freeze_for_every_backend(self):
        class StubBackend(nn.Module):
            feature_dim = 512

            def __init__(self):
                super().__init__()
                self.scale = nn.Parameter(torch.ones(()))

            def forward(self, audio):
                values = torch.stack((audio.mean(1), audio.amax(1)), dim=1)
                return values.unsqueeze(-1).expand(-1, -1, self.feature_dim) * self.scale

        for name in ENCODER_SPECS:
            for batch_size in (1, 2):
                with self.subTest(encoder=name, batch_size=batch_size):
                    config = AudioEncoderConfig(model_arch=name, freeze=True)
                    backend = StubBackend()
                    model = AudioEncoderModel(config, backend=backend).train()
                    self.assertFalse(backend.training)
                    output = model(torch.randn(batch_size, 16000))
                    self.assertEqual(tuple(output.shape), (batch_size, 94, 768))
                    self.assertTrue(torch.isfinite(output).all())
                    output.sum().backward()
                    self.assertIsNone(backend.scale.grad)
                    self.assertIsNotNone(model.projection.weight.grad)

    def test_ten_second_windows_keep_order_and_last_window(self):
        class Extractor:
            def __call__(self, waveforms, sampling_rate, return_tensors):
                self.sample_rate = sampling_rate
                return {"input_values": torch.tensor(waveforms)}

        class Backbone:
            def __call__(self, input_values):
                value = input_values.mean(dim=1).reshape(-1, 1, 1)
                return SimpleNamespace(hidden_states=value)

        audio = torch.cat((torch.ones(10), torch.ones(10) * 2, torch.ones(5) * 3))
        extractor = Extractor()
        features = _windowed_features(
            audio.reshape(1, -1), 1, 10, extractor, Backbone(), "hidden_states"
        )
        self.assertEqual(extractor.sample_rate, 1)
        self.assertEqual(tuple(features.shape), (1, 3, 1))
        torch.testing.assert_close(features[0, :, 0], torch.tensor([1.0, 2.0, 1.5]))

    def test_short_clip_ignores_other_clips_batch_padding(self):
        class StubBackend(nn.Module):
            feature_dim = 1

            def forward(self, audio):
                return audio.mean(dim=1).reshape(-1, 1, 1)

        config = AudioEncoderConfig(model_arch="dasheng", hidden_size=1, seq_len=2)
        model = AudioEncoderModel(config, backend=StubBackend())
        short = torch.ones(10)
        long = torch.ones(20) * 2
        padded = torch.stack((torch.cat((short, torch.zeros(10))), long))
        result = model(padded, lengths=[10, 20])
        reference = model(short.reshape(1, -1))
        self.assertEqual(tuple(result.shape), (2, 2, 1))
        torch.testing.assert_close(result[0:1], reference)
        torch.testing.assert_close(result[1, :, 0], torch.full((2,), 2.0))

    def test_invalid_lengths_are_rejected(self):
        class StubBackend(nn.Module):
            feature_dim = 1

            def forward(self, audio):
                return audio.mean(dim=1).reshape(-1, 1, 1)

        model = AudioEncoderModel(
            AudioEncoderConfig(hidden_size=1, seq_len=1), backend=StubBackend()
        )
        with self.assertRaisesRegex(ValueError, "lengths"):
            model(torch.ones(2, 10), lengths=[10])
        with self.assertRaisesRegex(ValueError, "lengths"):
            model(torch.ones(2, 10), lengths=[0, 10])


if __name__ == "__main__":
    unittest.main()
