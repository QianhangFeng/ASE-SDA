"""CPU audio preprocessing performed by DataLoader workers."""

import hashlib
import json

import torch
import torchaudio
import transformers
from torch.nn import functional as F

from models.encoder_specs import resolve_encoder_model
from models.pretrained_resources import hub_model_input


class AudioPreprocessor:
    def __init__(self, config):
        args = config["audio_encoder_args"]
        self.arch = args["model_arch"]
        self.sample_rate = config["audio_args"]["sr"]
        self.model_name, self.revision = resolve_encoder_model(
            self.arch, args.get("model_name"), args.get("revision"),
        )
        self.beats_window_seconds = args.get("beats_window_seconds")
        self.extractor = None
        self.window_size = None

        if self.arch == "clap":
            from transformers import ClapFeatureExtractor

            source, kwargs = hub_model_input(self.arch, self.model_name, self.revision)
            self.extractor = ClapFeatureExtractor.from_pretrained(source, **kwargs)
            if self.extractor.sampling_rate != self.sample_rate:
                raise ValueError("CLAP feature extractor sample rate does not match the audio data.")
            self.window_size = int(self.extractor.nb_max_samples)
        elif self.arch == "dasheng":
            from transformers import AutoConfig, AutoFeatureExtractor

            source, kwargs = hub_model_input(self.arch, self.model_name, self.revision)
            self.extractor = AutoFeatureExtractor.from_pretrained(source, trust_remote_code=True, **kwargs)
            model_config = AutoConfig.from_pretrained(source, trust_remote_code=True, **kwargs)
            if self.extractor.sampling_rate != self.sample_rate:
                raise ValueError("Dasheng feature extractor sample rate does not match the audio data.")
            self.window_size = int(model_config.encoder_kwargs["target_length"])
        elif self.arch == "beats":
            if self.beats_window_seconds is not None:
                if self.beats_window_seconds <= 0:
                    raise ValueError("beats_window_seconds must be positive.")
                self.window_size = int(self.beats_window_seconds * self.sample_rate)
        else:
            raise ValueError(f"Unsupported audio encoder: {self.arch}")

        settings = {
            "arch": self.arch,
            "sample_rate": self.sample_rate,
            "model_name": self.model_name,
            "revision": self.revision,
            "window_size": self.window_size,
            "clap_padding": "pad",
            "clap_truncation": "rand_trunc",
            "beats_fbank": "kaldi-128-25ms-10ms-15.41663-6.55582-v1",
            "extractor": self.extractor.to_dict() if self.extractor else None,
            "transformers_version": transformers.__version__,
            "torchaudio_version": torchaudio.__version__,
        }
        self.recipe = json.dumps(settings, sort_keys=True, default=str)
        self.fingerprint = hashlib.sha256(self.recipe.encode()).hexdigest()

    def prepare(self, waveform):
        """Return ordered model inputs and each window's unpadded sample/frame count."""
        waveform = torch.as_tensor(waveform, dtype=torch.float32)
        if waveform.ndim != 1 or waveform.numel() == 0:
            raise ValueError("Expected a nonempty mono waveform.")

        if self.arch == "clap":
            pieces = waveform.split(self.window_size)
            prepared = []
            for piece in pieces:
                values = self.extractor(
                    piece.numpy(), sampling_rate=self.sample_rate,
                    padding="pad", truncation="rand_trunc", return_tensors="pt"
                )
                prepared.append(({
                    "input_features": values["input_features"][0],
                    "is_longer": values["is_longer"][0],
                }, piece.numel()))
            return prepared

        if self.arch == "dasheng":
            values = self.extractor(
                waveform.unsqueeze(0), sampling_rate=self.sample_rate,
                return_tensors="pt"
            )
            mel = torch.as_tensor(values["input_values"][0], dtype=torch.float32)  # [64, frames]
            if mel.ndim != 2:
                raise ValueError("Dasheng preprocessing must return [mel, time].")
            prepared = []
            for piece in mel.split(self.window_size, dim=-1):
                valid = piece.shape[-1]
                prepared.append(({
                    "input_values": F.pad(piece, (0, self.window_size - valid))
                }, valid))
            return prepared

        from torchaudio.compliance.kaldi import fbank

        pieces = waveform.split(self.window_size) if self.window_size else (waveform,)
        prepared = []
        for piece in pieces:
            features = fbank(
                piece.unsqueeze(0) * (2 ** 15), num_mel_bins=128,
                sample_frequency=self.sample_rate, frame_length=25, frame_shift=10,
            )
            features = (features - 15.41663) / (2 * 6.55582)  # [frames, 128]
            prepared.append(({"input_values": features}, features.shape[0]))
        return prepared


class SpecExtractor:
    """Computes the mel spectrogram used for the paper's spectrogram noise.

    We tried to match the original librosa call: 64 mel bands, power spectrogram, no log.
    The original ran at 32 kHz, but our encoders run at 16 kHz (Dasheng, BEATs) or 48 kHz
    (CLAP), so the window and hop are scaled to keep the same timing: 32 ms windows every
    10 ms. f_max also has to stay under half the sample rate (8 kHz at 16 kHz).
    """

    def __init__(self, audio_args):
        sample_rate = audio_args["sr"]
        self.transform = torchaudio.transforms.MelSpectrogram(
            sample_rate=sample_rate,
            n_fft=int(round(1024 * sample_rate / 32000)),
            hop_length=sample_rate // 100,
            n_mels=audio_args.get("n_mels", 64),
            f_min=audio_args.get("f_min", 50),
            f_max=min(audio_args.get("f_max", 14000), sample_rate / 2),
            power=2.0,
        )

    def __call__(self, waveform):
        return self.transform(waveform)  # [n_mels, frames]


class AudioCollator:
    def __init__(self, config, preprocessor=None, with_specs=False):
        self.config = config
        self.preprocessor = preprocessor
        # Only the training collator gets a spectrogram extractor (with_specs=True);
        # validation doesn't need specs because the noise is only added during training.
        self.spec_extractor = SpecExtractor(config["audio_args"]) if with_specs else None

    def __call__(self, batch):
        valid_batch = [item for item in batch if item[0] is not None]
        if not valid_batch:
            return None, None, None
        if self.preprocessor is None:
            self.preprocessor = AudioPreprocessor(self.config)

        windows, owners, valid_units, sample_keys = [], [], [], []
        captions, names, specs = [], [], []
        seen_keys = set()
        for owner, (waveform, caption, name, _) in enumerate(valid_batch):
            waveform = torch.as_tensor(waveform, dtype=torch.float32)
            sample_key = hashlib.sha256(waveform.numpy().tobytes()).hexdigest()
            sample_keys.append(sample_key)
            captions.append(caption)
            names.append(name)
            # We compute the spectrogram here, on the DataLoader workers (CPU), so the GPU
            # doesn't have to. Every clip gets one, even duplicates, so specs line up with the batch.
            if self.spec_extractor is not None:
                specs.append(self.spec_extractor(waveform))
            if sample_key in seen_keys:
                continue
            seen_keys.add(sample_key)
            for inputs, length in self.preprocessor.prepare(waveform):
                windows.append(inputs)
                owners.append(owner)
                valid_units.append(length)

        if not windows:
            raise ValueError("No audio windows were produced by preprocessing.")
        if self.preprocessor.arch == "beats":
            max_frames = max(window["input_values"].shape[0] for window in windows)
            model_inputs = {
                "input_values": torch.stack([
                    F.pad(window["input_values"],
                          (0, 0, 0, max_frames - window["input_values"].shape[0]))
                    for window in windows
                ])
            }
        else:
            model_inputs = {
                key: torch.stack([window[key] for window in windows])
                for key in windows[0]
            }

        audio_batch = {
            "inputs": model_inputs,  # [windows, model-specific dimensions]
            "owners": owners,
            "valid_units": valid_units,
            "sample_keys": sample_keys,
            "preprocess_fingerprint": self.preprocessor.fingerprint,
            "window_size": self.preprocessor.window_size,
        }
        if self.spec_extractor is not None:
            # Clips have different lengths, so pad the spectrograms with zeros up to the
            # longest one and remember each clip's real number of frames.
            spec_lengths = [spec.shape[1] for spec in specs]
            audio_batch["specs"] = torch.stack([
                F.pad(spec, (0, max(spec_lengths) - spec.shape[1])) for spec in specs
            ])  # [batch, n_mels, max_frames]
            audio_batch["spec_lengths"] = spec_lengths
        return audio_batch, captions, names


class OfflineAudioCollator:
    """Pad cached, unprojected tokens without running an audio preprocessor."""

    def __init__(self, config, with_specs=False):
        # Online-only augmentation flags must not construct a spectrogram
        # extractor or require a waveform in offline mode.
        self.spec_extractor = None

    def __call__(self, batch):
        if not batch:
            return None, None, None
        features, masks, captions, names = [], [], [], []
        for record, caption, name, _ in batch:
            feature = record["features"]
            if feature.ndim != 2 or feature.shape[0] == 0:
                raise ValueError(f"Cached audio feature is empty or not 2D: {name}")
            mask = record.get("attention_mask")
            if mask is None:
                mask = torch.ones(feature.shape[0], dtype=torch.bool)
            if mask.shape != feature.shape[:1] or mask.dtype != torch.bool:
                raise ValueError(f"Cached audio mask has the wrong shape or type: {name}")
            features.append(feature.to(torch.float32))
            masks.append(mask)
            captions.append(caption)
            names.append(name)
        raw = torch.nn.utils.rnn.pad_sequence(features, batch_first=True)
        mask = torch.nn.utils.rnn.pad_sequence(masks, batch_first=True, padding_value=False)
        audio_batch = {"raw_features": raw, "attention_mask": mask}
        return audio_batch, captions, names
