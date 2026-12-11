"""Populate a persistent frozen-backbone feature cache for unique training audio."""

import argparse
from pathlib import Path

import pytorch_lightning as pl
import torch
from ruamel.yaml import YAML
from torch.utils.data import DataLoader, Dataset

from data_handling.audio_preprocessing import AudioCollator
from data_handling.caption_dataset import resample
from data_handling.captionmodule import Total_dataset
from models.audio_encoder import AudioEncoderModel
from models.audio_encoder_config import AudioEncoderConfig
from models.encoder_specs import ENCODER_SPECS, encoder_spec, resolve_audio_args


class UniqueAudioDataset(Dataset):
    def __init__(self, paths, audio_args):
        self.paths = sorted(set(paths))
        self.audio_args = audio_args

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, index):
        path = self.paths[index]
        try:
            waveform = resample(
                path, self.audio_args["sr"], random_crop=False,
                max_duration_seconds=self.audio_args.get("max_duration_seconds"),
            )
        except (ValueError, RuntimeError, OSError):
            return None, None, None, None
        return waveform, "", Path(path).name, waveform.numel()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="settings/settings.yaml")
    parser.add_argument("--cache-dir", required=True)
    parser.add_argument("--encoder", choices=tuple(ENCODER_SPECS))
    parser.add_argument("--model-name")
    parser.add_argument("--beats-checkpoint")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--num-workers", type=int, default=4)
    args = parser.parse_args()

    with open(args.config) as stream:
        config = YAML(typ="safe", pure=True).load(stream)
    encoder_args = config["audio_encoder_args"]
    if args.encoder:
        encoder_args["model_arch"] = args.encoder
        encoder_args["model_name"] = encoder_spec(args.encoder)["model_name"]
    if args.model_name:
        encoder_args["model_name"] = args.model_name
    if args.beats_checkpoint:
        encoder_args["checkpoint_path"] = args.beats_checkpoint
    encoder_args["freeze"] = True
    encoder_args["cache_dir"] = args.cache_dir
    config["audio_args"] = resolve_audio_args(config)
    config["audio_args"]["random_crop"] = False

    dataset = Total_dataset(config)
    unique = UniqueAudioDataset(dataset.wav_paths, config["audio_args"])
    loader = DataLoader(
        unique, batch_size=args.batch_size, num_workers=args.num_workers,
        collate_fn=AudioCollator(config), shuffle=False,
    )
    model_config = AudioEncoderConfig(
        **encoder_args, audio_args=config["audio_args"],
        hidden_size=config["token_encoder_args"]["hidden_size"],
    )
    encoder = AudioEncoderModel(model_config).to(args.device).eval()
    processed = 0
    with torch.inference_mode():
        for audio_batch, _, _ in loader:
            if audio_batch is None:
                continue
            audio_batch["inputs"] = {
                key: value.to(args.device) for key, value in audio_batch["inputs"].items()
            }
            encoder(audio_batch)
            processed += len(audio_batch["sample_keys"])
    print(f"Cached {processed} unique audio files in {args.cache_dir}")


if __name__ == "__main__":
    main()
