"""Offline training and generation checks with a tiny, randomly initialized BART."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

try:
    import torch
    from torch import nn
    from transformers import BartConfig

    import models.new_bart_token_enc as caption_module
    from models.audio_encoder import AudioEncoderModel
except ModuleNotFoundError:
    torch = None


if torch is not None:
    class TinyTokenizer:
        pad_token_id = 0
        bos_token_id = 1
        eos_token_id = 2

        def get_vocab_size(self):
            return 32

        def encode_batch(self, captions):
            return [
                SimpleNamespace(ids=[1, 4 + index, 2, 0], attention_mask=[1, 1, 1, 0])
                for index, _ in enumerate(captions)
            ]

        def decode_batch(self, token_ids):
            return ["decoded" for _ in token_ids]


    class TinyBackend(nn.Module):
        feature_dim = 4

        def __init__(self):
            super().__init__()
            self.scale = nn.Parameter(torch.tensor(1.0))

        def forward(self, inputs, valid_units, window_size):
            values = inputs["input_values"][:, :2] * self.scale
            features = values.unsqueeze(-1).repeat(1, 1, self.feature_dim)
            return features, [min(2, length) for length in valid_units]


@unittest.skipIf(torch is None, "Caption dependencies are required for the BART flow test")
class CaptionFlowTests(unittest.TestCase):
    @staticmethod
    def tiny_bart_config():
        return BartConfig(
            vocab_size=32,
            d_model=16,
            encoder_layers=1,
            decoder_layers=1,
            encoder_attention_heads=2,
            decoder_attention_heads=2,
            encoder_ffn_dim=32,
            decoder_ffn_dim=32,
            max_position_embeddings=64,
            pad_token_id=0,
            bos_token_id=1,
            eos_token_id=2,
            decoder_start_token_id=2,
            dropout=0.0,
            attention_dropout=0.0,
        )

    def make_model(self):
        config = {
            "audio_args": {"sr": 16000},
            "audio_encoder_args": {"model_arch": "dasheng", "freeze": False},
            "token_encoder_args": {
                "hidden_size": 16, "max_position_embeddings": 64,
            },
            "text_decoder_args": {
                "name": "offline-tiny-bart", "hidden_size": 16, "pretrained": False,
            },
        }
        backend = TinyBackend()
        real_audio_encoder = AudioEncoderModel
        with (
            patch.object(
                caption_module, "AudioEncoderModel",
                side_effect=lambda encoder_config: real_audio_encoder(
                    encoder_config, backend=backend
                ),
            ),
            patch.object(
                caption_module.BartConfig, "from_pretrained",
                side_effect=lambda _: self.tiny_bart_config(),
            ),
            patch.object(
                caption_module.BartCaptionModel, "config_Small",
                side_effect=lambda _: self.tiny_bart_config(),
            ),
            patch.object(
                caption_module.AACTokenizer, "from_file",
                return_value=TinyTokenizer(),
            ),
        ):
            model = caption_module.BartCaptionModel(config)
        return model, backend

    @staticmethod
    def audio_batch():
        return {
            "inputs": {
                "input_values": torch.tensor([
                    [1.0, 2.0, 3.0, 4.0],
                    [5.0, 0.0, 0.0, 0.0],
                    [10.0, 11.0, 12.0, 13.0],
                ])
            },
            "owners": [0, 0, 1],
            "valid_units": [4, 1, 4],
            "sample_keys": ["clip-a", "clip-b"],
            "preprocess_fingerprint": "offline-tiny-bart",
            "window_size": 4,
        }

    def test_train_generate_and_decoder_mask(self):
        torch.manual_seed(7)
        model, backend = self.make_model()
        batch = self.audio_batch()
        captions = ["first caption", "second caption"]

        model.train()
        loss = model.training_step((batch, captions, ["a.wav", "b.wav"]), 0)
        self.assertTrue(torch.isfinite(loss))
        loss.backward()
        self.assertIsNotNone(backend.scale.grad)
        self.assertIsNotNone(model.encoder.projection.weight.grad)
        self.assertIsNotNone(model.token_encoder.input_projection.layers[1].weight.grad)
        self.assertIsNotNone(model.token_proj.layers[1].weight.grad)
        self.assertIsNotNone(model.decoder.lm_head.weight.grad)

        model.eval()
        with torch.no_grad():
            context, mask = model.encode_audio(batch)
            self.assertEqual(tuple(context.shape), (2, 3, 16))
            torch.testing.assert_close(mask.sum(1), torch.tensor([3, 2]))
            clean_loss = model.forward_decoder(captions, context, mask)
            poisoned = context.clone()
            poisoned[~mask] = 10000
            padded_loss = model.forward_decoder(captions, poisoned, mask)
            torch.testing.assert_close(clean_loss, padded_loss)

            generated = model.generate(audio_batch=batch, num_beams=2, max_length=5)
            self.assertEqual(generated, ["decoded", "decoded"])


if __name__ == "__main__":
    unittest.main()
