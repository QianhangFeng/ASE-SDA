"""Offline checks for the Q-Former token encoder, mixup and spectrogram noise."""

import unittest
from unittest.mock import patch

try:
    import torch
    from transformers import BartConfig

    import models.new_bart_token_enc as caption_module
    from models.audio_encoder import AudioEncoderModel
    from models.qformer_encoder import QFormerEncoder
    from models.augment import mask_aware_mixup
    from tests.test_caption_flow import CaptionFlowTests, TinyBackend, TinyTokenizer
except ModuleNotFoundError:
    torch = None

HIDDEN = 24  # Q-Former BERT layers use 12 heads, so the width must be divisible by 12
NUM_QUERIES = 3


def tiny_bart_config():
    return BartConfig(
        vocab_size=32, d_model=HIDDEN, encoder_layers=1, decoder_layers=1,
        encoder_attention_heads=2, decoder_attention_heads=2,
        encoder_ffn_dim=32, decoder_ffn_dim=32, max_position_embeddings=64,
        pad_token_id=0, bos_token_id=1, eos_token_id=2, decoder_start_token_id=2,
        dropout=0.0, attention_dropout=0.0,
    )


def make_model(**token_overrides):
    token_args = {
        "type": "qformer", "hidden_size": HIDDEN,
        "num_query_tokens": NUM_QUERIES, "qformer_layers": 1,
    }
    token_args.update(token_overrides)
    config = {
        "audio_args": {"sr": 16000},
        "audio_encoder_args": {"model_arch": "dasheng", "freeze": False},
        "token_encoder_args": token_args,
        "text_decoder_args": {"name": "offline-tiny-bart", "hidden_size": HIDDEN, "pretrained": False},
        "data_args": {"mixup": True},
        "optim_args": {},
    }
    backend = TinyBackend()
    real_audio_encoder = AudioEncoderModel
    with (
        patch.object(caption_module, "AudioEncoderModel",
                     side_effect=lambda encoder_config: real_audio_encoder(encoder_config, backend=backend)),
        patch.object(caption_module.BartConfig, "from_pretrained", side_effect=lambda _: tiny_bart_config()),
        patch.object(caption_module.BartCaptionModel, "config_Small", side_effect=lambda _: tiny_bart_config()),
        patch.object(caption_module.AACTokenizer, "from_file", return_value=TinyTokenizer()),
    ):
        model = caption_module.BartCaptionModel(config)
    return model


@unittest.skipIf(torch is None, "Caption dependencies are required for the Q-Former tests")
class QFormerEncoderTests(unittest.TestCase):
    def test_shape_and_padding_ignored(self):
        torch.manual_seed(0)
        qformer = QFormerEncoder(num_query_tokens=4, num_layers=1, audio_width=HIDDEN, hidden_size=HIDDEN).eval()
        tokens = torch.randn(2, 6, HIDDEN)
        mask = torch.ones(2, 6, dtype=torch.bool)
        mask[1, 4:] = False
        out = qformer(tokens, mask)
        self.assertEqual(tuple(out.shape), (2, 4, HIDDEN))
        poisoned = tokens.clone()
        poisoned[~mask] = 1000.0
        torch.testing.assert_close(out, qformer(poisoned, mask))


@unittest.skipIf(torch is None, "Caption dependencies are required for the Q-Former tests")
class AugmentTests(unittest.TestCase):
    def test_mixup_lambda_and_union_mask(self):
        torch.manual_seed(3)
        tokens = torch.zeros(2, 4, 2)
        tokens[0, :4] = 1.0
        tokens[1, :2] = 3.0
        mask = torch.tensor([[True] * 4, [True, True, False, False]])
        mixed, mixed_mask, info = mask_aware_mixup(tokens, mask)
        lam = info["lam"].item()
        self.assertGreaterEqual(lam, 0.5)
        self.assertTrue(mixed_mask.all())  # union of both clips
        torch.testing.assert_close(mixed[0, 0], torch.full((2,), lam * 1 + (1 - lam) * 3))
        torch.testing.assert_close(mixed[1, 3], torch.full((2,), (1 - lam) * 1))

    def test_mixup_single_clip_unchanged(self):
        tokens, mask = torch.randn(1, 3, 2), torch.ones(1, 3, dtype=torch.bool)
        mixed, mixed_mask, info = mask_aware_mixup(tokens, mask)
        self.assertIs(mixed, tokens)
        self.assertIsNone(info)


@unittest.skipIf(torch is None, "Caption dependencies are required for the Q-Former tests")
class QFormerCaptionFlowTests(unittest.TestCase):
    def test_train_step_and_generate(self):
        torch.manual_seed(7)
        model = make_model()
        batch = CaptionFlowTests.audio_batch()
        captions = ["first caption", "second caption"]

        model.train()
        loss = model.training_step((batch, captions, ["a.wav", "b.wav"]), 0)
        self.assertTrue(torch.isfinite(loss))
        loss.backward()
        self.assertIsNotNone(model.qformer.query_tokens.grad)
        self.assertIsNotNone(model.token_proj.layers[1].weight.grad)

        model.eval()
        with torch.no_grad():
            context, mask = model.encode_audio(batch)
            # memory = [3 queries ; up to 3 audio tokens]; clip lengths are 3 and 2 audio tokens
            self.assertEqual(tuple(context.shape), (2, NUM_QUERIES + 3, HIDDEN))
            torch.testing.assert_close(mask.sum(1), torch.tensor([NUM_QUERIES + 3, NUM_QUERIES + 2]))
            self.assertEqual(model.generate(audio_batch=batch, num_beams=2, max_length=5),
                             ["decoded", "decoded"])

    def test_queries_only(self):
        model = make_model(use_audio_tokens=False).eval()
        with torch.no_grad():
            context, mask = model.encode_audio(CaptionFlowTests.audio_batch())
        self.assertEqual(tuple(context.shape), (2, NUM_QUERIES, HIDDEN))
        self.assertTrue(mask.all())


if __name__ == "__main__":
    unittest.main()
