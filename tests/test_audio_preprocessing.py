"""Offline tests for waveform resampling, cropping, and collation."""

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

try:
    import torch

    import data_handling.caption_dataset as caption_dataset
    from data_handling.audio_preprocessing import AudioCollator
except ModuleNotFoundError as exc:
    if exc.name not in {"torch", "torchaudio", "soundfile", "pandas", "numpy"}:
        raise
    torch = None


if torch is not None:
    class FakeBeatsPreprocessor:
        arch = "beats"
        fingerprint = "fake-fbank-v1"
        window_size = None

        def prepare(self, waveform):
            fbank = waveform.unsqueeze(-1).expand(-1, 128)
            return [({"input_values": fbank}, waveform.numel())]


@unittest.skipIf(torch is None, "PyTorch, Torchaudio, and Pandas are required")
class AudioPreprocessingTests(unittest.TestCase):
    def test_soundfile_fallback_loads_stereo_wav_when_torchaudio_fails(self):
        frames = torch.tensor([
            [0.25, 0.5],
            [-0.25, 0.75],
            [0.5, -0.5],
        ])
        with TemporaryDirectory() as directory:
            path = Path(directory) / "stereo.wav"
            caption_dataset.sf.write(path, frames.numpy(), 8000, subtype="FLOAT")
            with patch.object(caption_dataset.torchaudio, "load",
                              side_effect=RuntimeError("TorchCodec cannot load FFmpeg")):
                result = caption_dataset.resample(path, expect_sr=8000)

        torch.testing.assert_close(result, frames.mean(dim=1))

    def test_resample_converts_mono_audio_to_target_sample_count(self):
        stereo = torch.stack((torch.arange(8, dtype=torch.float32),
                              torch.arange(8, dtype=torch.float32) + 8))
        expected_mono = stereo.mean(dim=0)
        with (
            patch.object(caption_dataset.torchaudio, "load", return_value=(stereo, 8)),
            patch.object(
                caption_dataset.torchaudio.functional, "resample",
                side_effect=lambda audio, source, target: audio.repeat_interleave(2),
            ) as resampling,
        ):
            result = caption_dataset.resample("clip.wav", expect_sr=16)

        self.assertEqual(result.numel(), 16)
        torch.testing.assert_close(result, expected_mono.repeat_interleave(2))
        self.assertEqual(resampling.call_count, 1)
        args, kwargs = resampling.call_args
        torch.testing.assert_close(args[0], expected_mono)
        self.assertEqual(args[1:], (8, 16))
        self.assertEqual(kwargs, {})

    def test_matching_sample_rate_does_not_resample(self):
        stereo = torch.tensor([[1.0, 2.0, 3.0], [3.0, 4.0, 5.0]])
        with (
            patch.object(caption_dataset.torchaudio, "load", return_value=(stereo, 16)),
            patch.object(caption_dataset.torchaudio.functional, "resample") as resampling,
        ):
            result = caption_dataset.resample("clip.wav", expect_sr=16)

        torch.testing.assert_close(result, torch.tensor([2.0, 3.0, 4.0]))
        resampling.assert_not_called()

    def test_center_crop_is_measured_after_resampling(self):
        waveform = torch.arange(8, dtype=torch.float32).unsqueeze(0)
        resampled = waveform[0].repeat_interleave(2)
        with (
            patch.object(caption_dataset.torchaudio, "load", return_value=(waveform, 8)),
            patch.object(
                caption_dataset.torchaudio.functional, "resample",
                return_value=resampled,
            ) as resampling,
        ):
            result = caption_dataset.resample(
                "clip.wav", expect_sr=16, max_duration_seconds=0.5
            )

        resampling.assert_called_once()
        self.assertEqual(result.numel(), 8)
        torch.testing.assert_close(result, resampled[4:12])

    def test_random_crop_range_uses_resampled_length(self):
        waveform = torch.arange(8, dtype=torch.float32).unsqueeze(0)
        resampled = waveform[0].repeat_interleave(2)
        with (
            patch.object(caption_dataset.torchaudio, "load", return_value=(waveform, 8)),
            patch.object(
                caption_dataset.torchaudio.functional, "resample",
                return_value=resampled,
            ),
            patch.object(caption_dataset.random, "randint", return_value=6) as randint,
        ):
            result = caption_dataset.resample(
                "clip.wav", expect_sr=16, random_crop=True,
                max_duration_seconds=0.5,
            )

        randint.assert_called_once_with(0, 8)
        torch.testing.assert_close(result, resampled[6:14])

    def test_collator_pads_variable_fbanks_and_reuses_duplicate_audio(self):
        collator = AudioCollator({}, preprocessor=FakeBeatsPreprocessor())
        audio_batch, captions, names = collator([
            (torch.tensor([1.0, 2.0]), "first", "a.wav", 2),
            (torch.tensor([10.0, 11.0, 12.0, 13.0]), "second", "b.wav", 4),
            (torch.tensor([1.0, 2.0]), "third", "a.wav", 2),
        ])

        self.assertEqual(captions, ["first", "second", "third"])
        self.assertEqual(names, ["a.wav", "b.wav", "a.wav"])
        self.assertEqual(audio_batch["owners"], [0, 1])
        self.assertEqual(audio_batch["valid_units"], [2, 4])
        self.assertEqual(audio_batch["sample_keys"][0], audio_batch["sample_keys"][2])
        self.assertEqual(tuple(audio_batch["inputs"]["input_values"].shape), (2, 4, 128))
        self.assertTrue(torch.all(audio_batch["inputs"]["input_values"][0, 2:] == 0))
        torch.testing.assert_close(
            audio_batch["inputs"]["input_values"][1, :, 0],
            torch.tensor([10.0, 11.0, 12.0, 13.0]),
        )


if __name__ == "__main__":
    unittest.main()
