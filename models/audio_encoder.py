"""CLAP, Dasheng and BEATs adapters with a common [batch, time, channels] output."""

from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from models.audio_encoder_config import AudioEncoderConfig


def _audio_windows(audio, sample_rate, seconds):
    """Yield full-size windows, padding only the last window of a clip."""
    samples = audio.shape[1]
    window_samples = sample_rate * seconds
    window_count = (samples + window_samples - 1) // window_samples
    padded = F.pad(audio.float(), (0, window_count * window_samples - samples))
    for index in range(window_count):
        start = index * window_samples
        yield padded[:, start:start + window_samples]


def _windowed_features(audio, sample_rate, seconds, feature_extractor, backbone, output_key):
    """Run a 10-second model on every window of a longer captioning clip."""
    outputs = []
    for windows in _audio_windows(audio, sample_rate, seconds):
        # Hugging Face audio feature extractors work on CPU NumPy waveforms.
        waveforms = [window.detach().cpu().numpy() for window in windows]
        inputs = feature_extractor(
            waveforms, sampling_rate=sample_rate, return_tensors="pt"
        )
        inputs = {key: value.to(audio.device) for key, value in inputs.items()}
        features = getattr(backbone(**inputs), output_key)
        if features.ndim != 3 or features.shape[0] != audio.shape[0]:
            raise ValueError(f"Expected {output_key} with shape [batch, time, channels].")
        outputs.append(features)
    return torch.cat(outputs, dim=1)


class ClapBackend(nn.Module):
    def __init__(self, config):
        super().__init__()
        from transformers import ClapAudioModel, ClapFeatureExtractor

        self.backbone = ClapAudioModel.from_pretrained(config.model_name)
        self.feature_extractor = ClapFeatureExtractor.from_pretrained(config.model_name)
        self.feature_dim = self.backbone.config.hidden_size
        if self.feature_extractor.sampling_rate != config.sample_rate:
            raise ValueError("CLAP checkpoint feature extractor must use 48000 Hz.")
        self.sample_rate = config.sample_rate

    def forward(self, audio):
        return _windowed_features(
            audio, self.sample_rate, 10, self.feature_extractor,
            self.backbone, "last_hidden_state"
        )


class DashengBackend(nn.Module):
    def __init__(self, config):
        super().__init__()
        from transformers import AutoFeatureExtractor, AutoModel

        # This model publishes custom Hugging Face code; use a trusted model id/path.
        self.feature_extractor = AutoFeatureExtractor.from_pretrained(
            config.model_name, trust_remote_code=True
        )
        self.backbone = AutoModel.from_pretrained(
            config.model_name, outputdim=None, trust_remote_code=True
        )
        self.feature_dim = self.backbone.config.encoder_kwargs["embed_dim"]
        if self.feature_extractor.sampling_rate != config.sample_rate:
            raise ValueError("Dasheng checkpoint feature extractor must use 16000 Hz.")
        self.sample_rate = config.sample_rate

    def forward(self, audio):
        return _windowed_features(
            audio, self.sample_rate, 10, self.feature_extractor,
            self.backbone, "hidden_states"
        )


class BeatsBackend(nn.Module):
    def __init__(self, config):
        super().__init__()
        if not config.checkpoint_path:
            raise ValueError("BEATs requires audio_encoder_args.checkpoint_path.")
        checkpoint_path = Path(config.checkpoint_path).expanduser()
        if not checkpoint_path.is_file():
            raise FileNotFoundError(f"BEATs checkpoint not found: {checkpoint_path}")
        try:
            # Put the official microsoft/unilm/beats directory on PYTHONPATH.
            from BEATs import BEATs, BEATsConfig
        except ImportError as exc:
            raise ImportError(
                "BEATs needs the official microsoft/unilm/beats code on PYTHONPATH."
            ) from exc

        # Only load checkpoints from a source you trust. The official file contains
        # a configuration and model state dict, not just tensor weights.
        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        beats_config = BEATsConfig(checkpoint["cfg"])
        self.backbone = BEATs(beats_config)
        self.backbone.load_state_dict(checkpoint["model"])
        self.feature_dim = beats_config.encoder_embed_dim

    def forward(self, audio):
        outputs = []
        for windows in _audio_windows(audio, 16000, 10):
            features, _ = self.backbone.extract_features(windows)
            if features.ndim != 3:
                raise ValueError(
                    "BEATs returned clip-level class scores; use a pre-trained "
                    "checkpoint, not an AudioSet fine-tuned classifier checkpoint."
                )
            outputs.append(features)
        return torch.cat(outputs, dim=1)


BACKENDS = {"clap": ClapBackend, "dasheng": DashengBackend, "beats": BeatsBackend}


class AudioEncoderModel(nn.Module):
    """Map backend features to the token encoder's configured shape."""

    def __init__(self, config: AudioEncoderConfig, backend=None):
        super().__init__()
        self.config = config
        self.backend = backend if backend is not None else BACKENDS[config.model_arch](config)
        if config.freeze:
            self.backend.requires_grad_(False)
            self.backend.eval()
        feature_dim = self.backend.feature_dim
        self.projection = (
            nn.Identity() if feature_dim == config.hidden_size
            else nn.Linear(feature_dim, config.hidden_size)
        )

    def train(self, mode=True):
        super().train(mode)
        if self.config.freeze:
            self.backend.eval()
        return self

    def _encode(self, audio):
        if self.config.freeze:
            with torch.no_grad():
                features = self.backend(audio)
        else:
            features = self.backend(audio)
        if features.ndim != 3 or features.shape[0] != audio.shape[0]:
            raise ValueError("Audio encoder must return [batch, time, channels].")
        if features.shape[-1] != self.backend.feature_dim:
            raise ValueError("Audio encoder feature width differs from its configuration.")
        features = self.projection(features)
        if features.shape[1] != self.config.seq_len:
            features = F.interpolate(
                features.transpose(1, 2), size=self.config.seq_len,
                mode="linear", align_corners=False
            ).transpose(1, 2)
        return features

    def forward(self, audio, lengths=None):
        if audio.ndim != 2 or audio.shape[0] == 0 or audio.shape[1] == 0:
            raise ValueError("Audio input must have shape [nonempty batch, nonempty samples].")
        if lengths is None:
            return self._encode(audio)

        lengths = torch.as_tensor(lengths)
        if lengths.ndim != 1 or lengths.numel() != audio.shape[0]:
            raise ValueError("Audio lengths must contain one valid sample count per clip.")
        lengths = lengths.detach().cpu().tolist()
        if any(
            length <= 0 or length > audio.shape[1] or int(length) != length
            for length in lengths
        ):
            raise ValueError("Audio lengths must contain one valid sample count per clip.")
        if all(length == audio.shape[1] for length in lengths):
            return self._encode(audio)

        # A batch's right padding must not become another window of a short clip.
        return torch.cat(
            [self._encode(audio[index:index + 1, :int(length)])
             for index, length in enumerate(lengths)],
            dim=0,
        )
