"""Generate captions for audio files with a trained Lightning checkpoint."""

import argparse
import csv
import json
from pathlib import Path
from uuid import UUID

import torch

from data_handling.audio_preprocessing import AudioCollator, OfflineAudioCollator
from data_handling.caption_dataset import resample
from models.audio_encoder import AudioEncoderModel
from models.audio_encoder_config import AudioEncoderConfig
from models.encoder_specs import resolve_audio_args
from models.new_bart_token_enc import BartCaptionModel
from tools.experiments import checkpoint_source, read_config


EXPERIMENT_ROOT = Path(__file__).resolve().parents[1] / "outputs" / "experiments"


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--experiment", type=UUID, help="Experiment ID; use its best checkpoint")
    source.add_argument("--checkpoint", type=Path, help="Path to a Lightning .ckpt file")
    parser.add_argument("audio", type=Path, nargs="+", help="Audio files to caption, e.g. WAV or FLAC")
    parser.add_argument("--config", type=Path,
                        help="Original resolved training YAML if not stored with the checkpoint")
    parser.add_argument("--output", type=Path, help="Also write captions to this CSV file")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    args = parser.parse_args()
    if args.experiment:
        directory = EXPERIMENT_ROOT / str(args.experiment)
        selection_path = directory / "checkpoints" / "selection.json"
        if not selection_path.is_file():
            last_checkpoint = directory / "checkpoints" / "last.ckpt"
            parser.error(f'No best checkpoint for {args.experiment}. For an unscored run, pass '
                         f'--checkpoint "{last_checkpoint}" instead.')
        selection = json.loads(selection_path.read_text(encoding="utf-8"))
        args.checkpoint = directory / selection["checkpoint"]
    try:
        args.checkpoint = args.checkpoint.expanduser().resolve(strict=True)
        args.audio = [path.expanduser().resolve(strict=True) for path in args.audio]
    except OSError as exc:
        parser.error(str(exc))
    if args.output:
        args.output = args.output.expanduser().resolve()
        if args.output in (args.checkpoint, *args.audio):
            parser.error("--output cannot overwrite an audio file or the checkpoint.")
    return args


def load_captioner(checkpoint_path, config_path, device):
    if config_path is None:
        _, config_path, _ = checkpoint_source(
            EXPERIMENT_ROOT, checkpoint_path, mode="caption", explicit_config=None,
        )
    config = read_config(config_path)
    config["audio_args"] = resolve_audio_args(config)
    encoder_args = config["audio_encoder_args"]
    encoder_args["cache_dir"] = None

    raw_encoder = None
    if encoder_args.get("feature_mode") == "offline":
        # Offline checkpoints contain the learned projection, not the backbone.
        # Extract the same raw tokens for new audio and keep the checkpoint layout intact.
        raw_encoder = AudioEncoderModel(AudioEncoderConfig(
            **encoder_args,
            audio_args=config["audio_args"],
            hidden_size=config["token_encoder_args"]["hidden_size"],
        )).to(device).eval()

    try:
        checkpoint = torch.load(checkpoint_path, map_location="cpu", mmap=True, weights_only=False)
    except RuntimeError as exc:
        if "mmap can only be used" not in str(exc):
            raise
        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    model = BartCaptionModel(config)
    model.load_state_dict(checkpoint["state_dict"], strict=True)
    model.on_load_checkpoint(checkpoint)
    return model.to(device).eval(), raw_encoder, config


@torch.inference_mode()
def caption_files(paths, model, raw_encoder, config):
    collate = AudioCollator(config)
    audio_args = config["audio_args"]
    for path in paths:
        waveform = resample(path, audio_args["sr"],
                            max_duration_seconds=audio_args.get("max_duration_seconds"))
        batch, _, _ = collate([(waveform, None, path.name, len(waveform))])
        if raw_encoder is not None:
            features, _ = raw_encoder.extract_raw(batch)
            batch, _, _ = OfflineAudioCollator(config)([
                ({"features": features[0]}, None, path.name, len(waveform)),
            ])
            batch = {key: value.to(model.device) for key, value in batch.items()}
        caption, = model.generate(audio_batch=batch, num_beams=model.selected_beam_size or 3)
        yield path, caption


def main():
    args = parse_args()
    accelerator = args.device
    if accelerator == "auto":
        accelerator = "cuda" if torch.cuda.is_available() else "cpu"
    model, raw_encoder, config = load_captioner(args.checkpoint, args.config, torch.device(accelerator))
    rows = []
    for path, caption in caption_files(args.audio, model, raw_encoder, config):
        print(f"{path}: {caption}")
        rows.append((path, caption))
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("w", encoding="utf-8", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(("audio", "caption"))
            writer.writerows(rows)
        print(f"Captions: {args.output}")


if __name__ == "__main__":
    main()
