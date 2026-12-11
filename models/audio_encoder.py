"""Batched audio backbones with variable-length token outputs."""

import math
from pathlib import Path

import torch
from torch import nn
from torch.nn.utils.rnn import pad_sequence

from models.audio_encoder_config import AudioEncoderConfig
from models.feature_cache import FeatureCache


class ClapBackend(nn.Module):
    def __init__(self, config):
        super().__init__()
        from transformers import ClapAudioModel

        self.backbone = ClapAudioModel.from_pretrained(
            config.model_name, revision=config.revision
        )
        audio = self.backbone.audio_encoder
        if audio.enable_fusion:
            raise ValueError("This CLAP adapter requires an unfused checkpoint.")
        frequency_bins = (
            audio.spec_size // (2 ** (len(audio.depths) - 1)) // audio.patch_stride[0]
        )
        self.feature_dim = self.backbone.config.hidden_size * frequency_bins

    def forward(self, inputs, valid_units, window_size):
        output = self.backbone(**inputs).last_hidden_state  # [windows, channels, grouped_freq, grouped_time]
        if not isinstance(output, torch.Tensor) or output.ndim != 4:
            raise ValueError("CLAP must return [windows, channels, frequency, grouped time].")
        # Undo CLAP's frequency grouping before exposing the chronological time axis.
        batch, channels, grouped_frequency, grouped_time = output.shape
        ratio = self.backbone.audio_encoder.freq_ratio
        if grouped_time % ratio:
            raise ValueError("CLAP grouped time is not divisible by its frequency ratio.")
        time = grouped_time // ratio
        output = output.reshape(batch, channels, grouped_frequency, ratio, time)
        output = output.permute(0, 1, 3, 2, 4).reshape(
            batch, channels, grouped_frequency * ratio, time
        )
        output = output.permute(0, 3, 1, 2).reshape(batch, time, -1)
        if output.shape[-1] != self.feature_dim:
            raise ValueError("CLAP output width does not match checkpoint geometry.")
        lengths = [max(1, min(time, math.ceil(time * n / window_size))) for n in valid_units]
        return output, lengths


class DashengBackend(nn.Module):
    def __init__(self, config):
        super().__init__()
        from transformers import AutoModel

        self.backbone = AutoModel.from_pretrained(
            config.model_name, outputdim=None, revision=config.revision,
            trust_remote_code=True,
        )
        kwargs = self.backbone.config.encoder_kwargs
        self.feature_dim = int(kwargs["embed_dim"])
        self.patch_size = int(kwargs["patch_size"][-1])
        self.patch_stride = int(kwargs["patch_stride"][-1])

    def forward(self, inputs, valid_units, window_size):
        output = self.backbone(**inputs).hidden_states  # [windows, time_patches, channels]
        if not isinstance(output, torch.Tensor) or output.ndim != 3:
            raise ValueError("Dasheng hidden_states must be [windows, time, channels].")
        lengths = [
            max(0, (n - self.patch_size) // self.patch_stride + 1)
            for n in valid_units
        ]
        if any(length > output.shape[1] for length in lengths):
            raise ValueError("Dasheng returned fewer tokens than its patch configuration predicts.")
        return output, lengths


class BeatsBackend(nn.Module):
    def __init__(self, config):
        super().__init__()
        if not config.checkpoint_path:
            raise ValueError("BEATs requires audio_encoder_args.checkpoint_path.")
        checkpoint_path = Path(config.checkpoint_path).expanduser()
        if not checkpoint_path.is_file():
            raise FileNotFoundError(f"BEATs checkpoint not found: {checkpoint_path}")
        try:
            from BEATs import BEATs, BEATsConfig
        except ImportError as exc:
            raise ImportError("Put the official microsoft/unilm/beats code on PYTHONPATH.") from exc

        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        beats_config = BEATsConfig(checkpoint["cfg"])
        if beats_config.finetuned_model:
            raise ValueError("Use a pretrained BEATs checkpoint, not a classifier checkpoint.")
        self.backbone = BEATs(beats_config)
        self.backbone.load_state_dict(checkpoint["model"])
        self.patch_size = int(beats_config.input_patch_size)
        self.feature_dim = int(beats_config.encoder_embed_dim)
        if self.patch_size <= 0:
            raise ValueError("The BEATs checkpoint has no valid input_patch_size.")

    def forward(self, inputs, valid_units, window_size):
        # Official BEATs preprocesses waveforms inside extract_features. The fbank
        # has already been computed by DataLoader workers, so only the trainable
        # patch and transformer path is run here.
        fbank = inputs["input_values"]  # [windows, frames, 128]
        if fbank.ndim != 3 or fbank.shape[-1] != 128:
            raise ValueError("BEATs requires [windows, frames, 128] fbanks.")
        patches = self.backbone.patch_embedding(fbank.unsqueeze(1))  # [windows, channels, time, freq]
        batch, channels, time_patches, frequency_patches = patches.shape
        valid_time = torch.as_tensor(
            [n // self.patch_size for n in valid_units], device=fbank.device
        )
        if (valid_time > time_patches).any():
            raise ValueError("BEATs returned fewer patches than the fbank length predicts.")
        token_mask = (
            torch.arange(time_patches, device=fbank.device)[None, :] >= valid_time[:, None]
        ).repeat_interleave(frequency_patches, dim=1)
        patches = patches.reshape(batch, channels, -1).transpose(1, 2)
        patches = self.backbone.layer_norm(patches)
        if self.backbone.post_extract_proj is not None:
            patches = self.backbone.post_extract_proj(patches)
        patches = self.backbone.dropout_input(patches)
        output, _ = self.backbone.encoder(patches, padding_mask=token_mask)
        if output.ndim != 3:
            raise ValueError("BEATs encoder must return [windows, tokens, channels].")
        lengths = (valid_time * frequency_patches).tolist()
        return output, lengths


BACKENDS = {"clap": ClapBackend, "dasheng": DashengBackend, "beats": BeatsBackend}


class AudioEncoderModel(nn.Module):
    """Encode all valid windows in mini-batches, then pad clip token sequences."""

    def __init__(self, config: AudioEncoderConfig, backend=None):
        super().__init__()
        self.config = config
        self.backend = backend if backend is not None else BACKENDS[config.model_arch](config)
        if config.freeze:
            self.backend.requires_grad_(False)
            self.backend.eval()
        self.projection = (
            nn.Identity() if self.backend.feature_dim == config.hidden_size
            else nn.Linear(self.backend.feature_dim, config.hidden_size)
        )
        self.cache = FeatureCache(config.cache_dir) if config.cache_dir and config.freeze else None
        self._backbone_digest = None

    def train(self, mode=True):
        super().train(mode)
        if self.config.freeze:
            self.backend.eval()
        return self

    def forward(self, audio_batch):
        inputs = audio_batch["inputs"]
        owners = audio_batch["owners"]
        valid_units = audio_batch["valid_units"]
        keys = audio_batch["sample_keys"]
        batch_size = len(keys)
        if not inputs or len(owners) != len(valid_units) or not owners:
            raise ValueError("Audio batch has no valid windows.")
        if min(owners) < 0 or max(owners) >= batch_size:
            raise ValueError("Audio window owner index is out of range.")

        parameter = next(self.projection.parameters(), None)
        if parameter is None:
            parameter = next(self.backend.parameters(), None)
        device = parameter.device if parameter is not None else next(iter(inputs.values())).device
        features_by_clip = [None] * batch_size
        first_owner = {}
        canonical = [first_owner.setdefault(sample_key, index) for index, sample_key in enumerate(keys)]
        if self.cache is not None:
            if self._backbone_digest is None:
                self._backbone_digest = self.cache.backbone_digest(self.backend)
            for index, sample_key in enumerate(keys):
                if canonical[index] != index:
                    continue
                cached = self.cache.load(
                    self._backbone_digest, audio_batch["preprocess_fingerprint"], sample_key
                )
                if cached is not None and cached.shape[-1] == self.backend.feature_dim:
                    features_by_clip[index] = cached.to(device)

        missing = [
            i for i, owner in enumerate(owners)
            if canonical[owner] == owner and features_by_clip[owner] is None
            and valid_units[i] >= getattr(self.backend, "patch_size", 1)
        ]
        parts = [[] for _ in range(batch_size)]
        for start in range(0, len(missing), self.config.backbone_batch_size):
            rows = missing[start:start + self.config.backbone_batch_size]
            selected = {name: value[rows].to(device) for name, value in inputs.items()}
            lengths = [valid_units[row] for row in rows]
            if self.config.model_arch == "beats":
                selected["input_values"] = selected["input_values"][:, :max(lengths)]
            if self.config.freeze:
                with torch.no_grad():
                    output, token_lengths = self.backend(
                        selected, lengths, audio_batch["window_size"]
                    )
            else:
                output, token_lengths = self.backend(
                    selected, lengths, audio_batch["window_size"]
                )
            if output.ndim != 3 or output.shape[0] != len(rows):
                raise ValueError("Audio backbone must return [windows, tokens, channels].")
            if len(token_lengths) != len(rows):
                raise ValueError("Audio backbone returned the wrong number of token lengths.")
            if output.shape[-1] != self.backend.feature_dim:
                raise ValueError("Audio backbone feature width differs from its configuration.")
            for position, row in enumerate(rows):
                length = token_lengths[position]
                if length < 0 or length > output.shape[1]:
                    raise ValueError("Invalid audio token length returned by backbone.")
                if length:
                    parts[owners[row]].append(output[position, :length].float())

        for index in range(batch_size):
            if canonical[index] != index:
                features_by_clip[index] = features_by_clip[canonical[index]]
                continue
            if features_by_clip[index] is None:
                if not parts[index]:
                    raise ValueError("An audio clip produced no valid tokens.")
                features_by_clip[index] = torch.cat(parts[index], dim=0)
                if self.cache is not None:
                    self.cache.save(
                        self._backbone_digest, audio_batch["preprocess_fingerprint"],
                        keys[index], features_by_clip[index],
                    )

        lengths = [features.shape[0] for features in features_by_clip]
        raw = pad_sequence(features_by_clip, batch_first=True)  # [batch, max_tokens, raw_width]
        mask = torch.arange(raw.shape[1], device=raw.device)[None, :] < torch.tensor(
            lengths, device=raw.device
        )[:, None]
        projected = self.projection(raw)  # [batch, max_tokens, hidden_size]
        return projected.masked_fill(~mask.unsqueeze(-1), 0), mask
