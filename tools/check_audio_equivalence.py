"""Compare real online audio outputs with offline cache reads for one encoder.

This check uses deterministic synthetic waveforms and the actual pretrained
backbone. The temporary source files are removed before offline loading.
"""

import argparse
import math
import tempfile
from pathlib import Path

import torch

from data_handling.audio_preprocessing import AudioCollator, OfflineAudioCollator
from models.audio_encoder import AudioEncoderModel, CachedAudioEncoderModel
from models.audio_encoder_config import AudioEncoderConfig
from models.consolidated_features import ConsolidatedFeatureStore
from models.encoder_specs import ENCODER_SPECS
from models.feature_cache import OfflineFeatureStore


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--encoder", required=True, choices=tuple(ENCODER_SPECS))
    parser.add_argument("--model-name")
    parser.add_argument("--beats-checkpoint")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--duration-seconds", type=float, default=1.0)
    args = parser.parse_args()
    if args.duration_seconds <= 0:
        parser.error("--duration-seconds must be positive")
    if args.encoder == "beats" and not args.beats_checkpoint:
        parser.error("--beats-checkpoint is required for BEATs")

    torch.manual_seed(17)
    sample_rate = ENCODER_SPECS[args.encoder]["sample_rate"]
    encoder_args = {
        "model_arch": args.encoder,
        "model_name": args.model_name or ENCODER_SPECS[args.encoder]["model_name"],
        "checkpoint_path": args.beats_checkpoint,
        "freeze": True,
        "cache_dir": None,
    }
    config = {"audio_args": {"sr": sample_rate}, "audio_encoder_args": encoder_args}
    online = AudioEncoderModel(AudioEncoderConfig(
        **encoder_args, audio_args=config["audio_args"], hidden_size=768,
    )).to(args.device).eval()
    samples = max(sample_rate // 2, round(sample_rate * args.duration_seconds))
    time = torch.arange(samples, dtype=torch.float32) / sample_rate
    waveform = (0.01 * torch.sin(2 * math.pi * 440 * time)).contiguous()
    shorter = waveform[:max(sample_rate // 2, samples // 2)].contiguous()
    audio_batch, _, _ = AudioCollator(config)([
        (waveform, "long", "long.wav", waveform.numel()),
        (shorter, "short", "short.wav", shorter.numel()),
    ])
    audio_batch["inputs"] = {
        name: values.to(args.device) for name, values in audio_batch["inputs"].items()
    }
    with torch.inference_mode():
        raw, metadata = online.extract_raw(audio_batch)
        online_features, online_mask = online(audio_batch)

    with tempfile.TemporaryDirectory() as directory:
        store = OfflineFeatureStore(Path(directory) / "cache")
        identity = store.identity_from_config(config)
        paths = [Path(directory) / "long.wav", Path(directory) / "short.wav"]
        for path, features, details in zip(paths, raw, metadata):
            path.write_bytes(b"source removed before offline load")
            store.save(args.encoder, "development", path, features, details, identity)
            path.unlink()
        consolidated = ConsolidatedFeatureStore(store.root)
        consolidated.consolidate(args.encoder, "development", paths, identity, store, verify_samples=2)
        frequency_patches = (
            metadata[0]["windows"][0]["frequency_patches"]
            if args.encoder == "clap" else 1
        )
        offline = CachedAudioEncoderModel(
            raw[0].shape[1], 768, frequency_patches=frequency_patches,
        ).to(args.device).eval()
        offline.projection.load_state_dict(online.projection.state_dict())
        for loading in ("mmap", "preload"):
            packed = consolidated.open(args.encoder, "development", identity, loading)
            offline_batch, _, _ = OfflineAudioCollator(config)([
                (packed[packed.index_for(path)], "caption", path.name, 0)
                for path in paths
            ])
            del packed  # close the Windows mapping before removing the archive
            offline_batch = {name: value.to(args.device) for name, value in offline_batch.items()}
            with torch.inference_mode():
                offline_features, offline_mask = offline(offline_batch)
            torch.testing.assert_close(online_mask, offline_mask, rtol=0, atol=0)
            torch.testing.assert_close(online_features, offline_features, rtol=0, atol=0)

    print(
        f"{args.encoder}: inputs={{{', '.join(f'{name}: {tuple(value.shape)}' for name, value in audio_batch['inputs'].items())}}}, "
        f"raw={[tuple(part.shape) for part in raw]}, "
        f"projected={tuple(online_features.shape)}, "
        f"valid_tokens={online_mask.sum(1).tolist()}, "
        f"frequency_patches={metadata[0]['windows'][0]['frequency_patches']}, "
        f"patch_size={metadata[0]['windows'][0]['patch_size']}, "
        f"mask_dtype={online_mask.dtype}, mmap/preload max_abs_diff=0, source_removed=True"
    )


if __name__ == "__main__":
    main()
