"""Offline feature batches keep masks correct and train downstream layers."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

try:
    import torch
    from transformers import BartConfig

    from data_handling.audio_preprocessing import OfflineAudioCollator
    from models.audio_encoder import CachedAudioEncoderModel
    import models.new_bart_token_enc as caption_module
except ModuleNotFoundError as exc:
    if exc.name not in {
        "torch", "torchaudio", "transformers", "pytorch_lightning", "soundfile",
        "pandas", "warmup_scheduler", "ruamel", "tokenizers",
    }:
        raise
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


@unittest.skipIf(torch is None, "Caption dependencies are required")
class OfflinePipelineTests(unittest.TestCase):
    @staticmethod
    def tiny_bart_config():
        return BartConfig(
            vocab_size=32, d_model=16, encoder_layers=1, decoder_layers=1,
            encoder_attention_heads=2, decoder_attention_heads=2,
            encoder_ffn_dim=32, decoder_ffn_dim=32,
            max_position_embeddings=64, pad_token_id=0, bos_token_id=1,
            eos_token_id=2, decoder_start_token_id=2,
            dropout=0.0, attention_dropout=0.0,
        )

    @staticmethod
    def offline_batch():
        collator = OfflineAudioCollator({"audio_args": {"sr": 16000}})
        short = torch.arange(8, dtype=torch.float32).reshape(2, 4)
        long = torch.arange(16, dtype=torch.float32).reshape(4, 4)
        audio_batch, captions, names = collator([
            ({"features": short}, "first sound", "short.wav", 2),
            ({"features": long}, "second sound", "long.wav", 4),
        ])
        return audio_batch, captions, names, short, long

    def test_collator_pads_variable_token_lengths_and_builds_mask(self):
        batch, captions, names, short, long = self.offline_batch()
        self.assertEqual(captions, ["first sound", "second sound"])
        self.assertEqual(names, ["short.wav", "long.wav"])
        self.assertEqual(tuple(batch["raw_features"].shape), (2, 4, 4))
        self.assertEqual(batch["attention_mask"].dtype, torch.bool)
        torch.testing.assert_close(batch["raw_features"][0, :2], short)
        torch.testing.assert_close(batch["raw_features"][1], long)
        self.assertTrue(torch.all(batch["raw_features"][0, 2:] == 0))
        self.assertEqual(batch["attention_mask"].tolist(),
                         [[True, True, False, False], [True] * 4])

    def test_cached_encoder_projection_receives_gradients(self):
        batch, _, _, _, _ = self.offline_batch()
        encoder = CachedAudioEncoderModel(feature_dim=4, hidden_size=16)
        output, mask = encoder(batch)
        self.assertEqual(tuple(output.shape), (2, 4, 16))
        self.assertEqual(mask.tolist(), batch["attention_mask"].tolist())
        self.assertTrue(torch.all(output[~mask] == 0))
        output[mask].sum().backward()
        self.assertIsNotNone(encoder.projection.weight.grad)
        self.assertGreater(encoder.projection.weight.grad.abs().sum().item(), 0)

    def test_clap_native_patches_group_only_after_cache_read(self):
        collator = OfflineAudioCollator({"audio_args": {"sr": 48000}})
        short = torch.arange(12, dtype=torch.float32).reshape(6, 2)
        long = torch.arange(24, dtype=torch.float32).reshape(12, 2)
        batch, _, _ = collator([
            ({"features": short}, "a", "a.wav", 6),
            ({"features": long}, "b", "b.wav", 12),
        ])
        model = CachedAudioEncoderModel(2, 4, frequency_patches=3)
        output, mask = model(batch)
        self.assertEqual(tuple(output.shape), (2, 4, 4))
        self.assertEqual(mask.tolist(), [[True, True, False, False], [True] * 4])
        torch.testing.assert_close(
            output[0, :2], model.projection(short.reshape(2, 6))
        )
        output[mask].sum().backward()
        self.assertIsNotNone(model.projection.weight.grad)

    def test_offline_captioner_never_constructs_audio_backbone_and_trains(self):
        config = {
            "audio_args": {"sr": 16000},
            "data_args": {"mixup": True, "use_spec": True},
            "audio_encoder_args": {
                "model_arch": "dasheng", "freeze": True,
                "feature_mode": "offline", "offline_feature_dim": 4,
            },
            "token_encoder_args": {"hidden_size": 16, "max_position_embeddings": 64},
            "text_decoder_args": {
                "name": "offline-tiny-bart", "hidden_size": 16, "pretrained": False,
            },
        }
        with (
            patch.object(caption_module, "AudioEncoderModel",
                         side_effect=AssertionError("backbone constructed")) as backbone,
            patch.object(caption_module.BartConfig, "from_pretrained",
                         side_effect=lambda _: self.tiny_bart_config()),
            patch.object(caption_module.BartCaptionModel, "config_Small",
                         side_effect=lambda _: self.tiny_bart_config()),
            patch.object(caption_module.AACTokenizer, "from_file",
                         return_value=TinyTokenizer()),
        ):
            for arch in ("clap", "dasheng", "beats"):
                with self.subTest(arch=arch):
                    config["audio_encoder_args"]["model_arch"] = arch
                    model = caption_module.BartCaptionModel(config)
                    self.assertFalse(model.use_mixup)
                    audio_batch, captions, names, _, _ = self.offline_batch()
                    model.train()
                    with patch.object(caption_module, "mask_aware_mixup",
                                      side_effect=AssertionError("mixup executed")):
                        loss = model.training_step((audio_batch, captions, names), 0)
                    self.assertTrue(torch.isfinite(loss))
                    loss.backward()
                    self.assertIsNotNone(model.encoder.projection.weight.grad)
                    self.assertIsNotNone(model.token_encoder.input_projection.layers[1].weight.grad)
                    self.assertIsNotNone(model.token_proj.layers[1].weight.grad)
                    self.assertIsNotNone(model.decoder.lm_head.weight.grad)

                    model.eval()
                    with torch.inference_mode():
                        context, mask = model.encode_audio(audio_batch)
                        self.assertEqual(tuple(mask.shape), (2, 4))
                        self.assertEqual(model.generate(
                            encoder_context=(context, mask), num_beams=2, max_length=5,
                        ), ["decoded", "decoded"])
        backbone.assert_not_called()


if __name__ == "__main__":
    unittest.main()
