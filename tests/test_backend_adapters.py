"""Offline shape and time-order checks for the three audio backend adapters."""

import unittest
from types import SimpleNamespace

try:
    import torch
    from torch import nn

    from models.audio_encoder import BeatsBackend, ClapBackend, DashengBackend
except ModuleNotFoundError as exc:
    if exc.name not in {"torch", "transformers"}:
        raise
    torch = None


if torch is not None:
    class FakeClapModel(nn.Module):
        def __init__(self, output):
            super().__init__()
            self.output = output
            self.audio_encoder = SimpleNamespace(freq_ratio=2)
            self.received_inputs = None

        def forward(self, **inputs):
            self.received_inputs = inputs
            return SimpleNamespace(last_hidden_state=self.output)


    class FakeDashengModel(nn.Module):
        def __init__(self, output):
            super().__init__()
            self.output = output

        def forward(self, **inputs):
            return SimpleNamespace(hidden_states=self.output)


    class FakePatchEmbedding(nn.Module):
        def forward(self, inputs):
            if inputs.shape != (2, 1, 8, 128):
                raise AssertionError("BEATs did not receive batched precomputed fbanks.")
            time_values = inputs[:, 0, ::2, 0]
            return torch.stack((time_values, time_values + 0.5), dim=-1).unsqueeze(1)


    class FakeBeatsTransformer(nn.Module):
        def __init__(self):
            super().__init__()
            self.received_mask = None

        def forward(self, patches, padding_mask):
            self.received_mask = padding_mask.clone()
            return patches, None


    class FakeBeatsModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.patch_embedding = FakePatchEmbedding()
            self.layer_norm = nn.Identity()
            self.post_extract_proj = None
            self.dropout_input = nn.Identity()
            self.encoder = FakeBeatsTransformer()


@unittest.skipIf(torch is None, "PyTorch and Transformers are required for backend tests")
class BackendAdapterTests(unittest.TestCase):
    @staticmethod
    def adapter_without_weights(adapter_type):
        adapter = adapter_type.__new__(adapter_type)
        nn.Module.__init__(adapter)
        return adapter

    def test_clap_ungroups_frequency_without_scrambling_time(self):
        adapter = self.adapter_without_weights(ClapBackend)
        grouped = torch.arange(24, dtype=torch.float32).reshape(2, 1, 2, 6)
        adapter.backbone = FakeClapModel(grouped)
        adapter.feature_dim = 1
        adapter.frequency_patches = 4

        features, lengths = adapter(
            {"input_features": torch.zeros(2, 1)}, valid_units=[4, 2], window_size=4
        )

        self.assertEqual(tuple(features.shape), (2, 12, 1))
        self.assertEqual(lengths, [12, 8])
        torch.testing.assert_close(features, torch.tensor([
            [0, 6, 3, 9, 1, 7, 4, 10, 2, 8, 5, 11],
            [12, 18, 15, 21, 13, 19, 16, 22, 14, 20, 17, 23],
        ], dtype=torch.float32).unsqueeze(-1))
        self.assertIn("input_features", adapter.backbone.received_inputs)

        adapter.backbone.output = grouped[..., :5]
        with self.assertRaisesRegex(ValueError, "grouped time"):
            adapter({"input_features": torch.zeros(2, 1)}, [4, 4], 4)

    def test_dasheng_keeps_hidden_state_time_axis_and_patch_lengths(self):
        adapter = self.adapter_without_weights(DashengBackend)
        hidden = torch.arange(30, dtype=torch.float32).reshape(2, 5, 3)
        adapter.backbone = FakeDashengModel(hidden)
        adapter.feature_dim = 3
        adapter.patch_size = 3
        adapter.patch_stride = 2

        features, lengths = adapter(
            {"input_values": torch.zeros(2, 4, 9)}, valid_units=[9, 5], window_size=9
        )

        torch.testing.assert_close(features, hidden)
        self.assertEqual(lengths, [4, 2])

        adapter.backbone.output = (hidden,)
        with self.assertRaisesRegex(ValueError, "hidden_states"):
            adapter({"input_values": torch.zeros(2, 4, 9)}, [9, 5], 9)

    def test_beats_patches_precomputed_fbanks_and_masks_invalid_tokens(self):
        adapter = self.adapter_without_weights(BeatsBackend)
        adapter.backbone = FakeBeatsModel()
        adapter.patch_size = 2
        adapter.feature_dim = 1
        fbanks = torch.zeros(2, 8, 128)
        fbanks[0, :, 0] = torch.arange(8)
        fbanks[1, :, 0] = torch.arange(10, 18)

        features, lengths = adapter(
            {"input_values": fbanks}, valid_units=[8, 5], window_size=None
        )

        self.assertEqual(tuple(features.shape), (2, 8, 1))
        self.assertEqual(lengths, [8, 4])
        torch.testing.assert_close(features[:, :, 0], torch.tensor([
            [0, 0.5, 2, 2.5, 4, 4.5, 6, 6.5],
            [10, 10.5, 12, 12.5, 14, 14.5, 16, 16.5],
        ]))
        torch.testing.assert_close(adapter.backbone.encoder.received_mask, torch.tensor([
            [False, False, False, False, False, False, False, False],
            [False, False, False, False, True, True, True, True],
        ]))

        with self.assertRaisesRegex(ValueError, "fbanks"):
            adapter({"input_values": torch.zeros(2, 8, 64)}, [8, 8], None)


if __name__ == "__main__":
    unittest.main()
