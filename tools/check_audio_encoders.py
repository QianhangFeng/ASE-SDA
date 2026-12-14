"""Smoke-test a real pretrained audio encoder without caption data or BART."""

import argparse

import torch

from data_handling.audio_preprocessing import AudioCollator
from models.audio_encoder import AudioEncoderModel
from models.audio_encoder_config import AudioEncoderConfig
from models.encoder_specs import ENCODER_SPECS


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--encoder", choices=tuple(ENCODER_SPECS), required=True)
    parser.add_argument("--model-name", help="Trusted Hugging Face id or local model directory")
    parser.add_argument("--revision", help="Override the Hugging Face revision")
    parser.add_argument("--beats-checkpoint", help="Override the managed BEATs checkpoint")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    config = AudioEncoderConfig(
        model_arch=args.encoder,
        model_name=args.model_name,
        revision=args.revision,
        checkpoint_path=args.beats_checkpoint,
    )
    model = AudioEncoderModel(config).to(args.device).eval()
    sample_rate = config.sample_rate
    preprocessing_config = {
        "audio_args": {"sr": sample_rate},
        "audio_encoder_args": {
            "model_arch": args.encoder, "model_name": config.model_name, "revision": config.revision,
        },
    }
    collator = AudioCollator(preprocessing_config)
    short = torch.randn(sample_rate) * 0.01
    long = torch.randn(sample_rate * 3) * 0.01
    audio_batch, _, _ = collator([
        (short, "", "short.wav", short.numel()),
        (long, "", "long.wav", long.numel()),
    ])
    audio_batch["inputs"] = {
        key: value.to(args.device) for key, value in audio_batch["inputs"].items()
    }

    with torch.inference_mode():
        features, mask = model(audio_batch)
    if features.ndim != 3 or features.shape[0] != 2 or features.shape[2] != config.hidden_size:
        raise RuntimeError(f"Unexpected encoder output shape: {tuple(features.shape)}")
    if mask.shape != features.shape[:2] or not torch.isfinite(features).all():
        raise RuntimeError("The audio features or attention mask are invalid.")
    if mask[0].sum() >= mask[1].sum() or features[~mask].abs().any():
        raise RuntimeError("Audio token lengths or padding mask are incorrect.")
    print(
        f"{args.encoder}: features={tuple(features.shape)}, "
        f"valid_tokens={mask.sum(dim=1).tolist()}, {sample_rate} Hz, {args.device}"
    )


if __name__ == "__main__":
    main()
