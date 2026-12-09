"""Smoke-test a real pretrained audio encoder without caption data or BART."""

import argparse

import torch

from models.audio_encoder import AudioEncoderModel
from models.audio_encoder_config import AudioEncoderConfig
from models.encoder_specs import ENCODER_SPECS


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--encoder", choices=tuple(ENCODER_SPECS), required=True)
    parser.add_argument("--model-name", help="Trusted Hugging Face id or local model directory")
    parser.add_argument("--beats-checkpoint", help="Official pre-trained BEATs .pt checkpoint")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    config = AudioEncoderConfig(
        model_arch=args.encoder,
        model_name=args.model_name,
        checkpoint_path=args.beats_checkpoint,
    )
    model = AudioEncoderModel(config).to(args.device).eval()
    sample_rate = config.sample_rate
    short_length = sample_rate * 5
    long_length = sample_rate * 10
    audio = torch.zeros(2, long_length, device=args.device)
    audio[0, :short_length] = torch.randn(short_length, device=args.device) * 0.01
    audio[1] = torch.randn(long_length, device=args.device) * 0.01

    with torch.inference_mode():
        features = model(audio, lengths=[short_length, long_length])
    expected_shape = (2, config.seq_len, config.hidden_size)
    if tuple(features.shape) != expected_shape or not torch.isfinite(features).all():
        raise RuntimeError(
            f"Unexpected encoder output: {tuple(features.shape)}; "
            f"expected finite {expected_shape}."
        )
    print(f"{args.encoder}: {tuple(features.shape)}, {sample_rate} Hz, {args.device}")


if __name__ == "__main__":
    main()
