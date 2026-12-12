"""Persistent cache for frozen, unprojected audio backbone features."""

import hashlib
import inspect
import json
import os
import pickle
import tempfile
from pathlib import Path

import torch

from models.encoder_specs import resolve_audio_args, resolve_encoder_model
from models.pretrained_resources import (
    BEATS_CHECKPOINT,
    BEATS_SOURCE_ARTIFACTS,
    ENCODER_ARTIFACTS,
    checkpoint_checksum,
    is_managed_hub_model,
)


class FeatureCache:
    def __init__(self, directory):
        self.directory = Path(directory).expanduser()
        self.directory.mkdir(parents=True, exist_ok=True)

    @staticmethod
    def backbone_digest(backbone):
        """Hash the loaded weights, including weights restored from a training checkpoint."""
        digest = hashlib.sha256()
        for module in (backbone, getattr(backbone, "backbone", None)):
            if module is None:
                continue
            try:
                digest.update(Path(inspect.getfile(type(module))).read_bytes())
            except (OSError, TypeError):
                digest.update(type(module).__qualname__.encode())
        for name, value in backbone.state_dict().items():
            tensor = value.detach().cpu().contiguous()
            digest.update(name.encode())
            digest.update(str(tensor.dtype).encode())
            digest.update(str(tuple(tensor.shape)).encode())
            digest.update(tensor.reshape(-1).view(torch.uint8).numpy().tobytes())
        return digest.hexdigest()

    def path_for(self, backbone_digest, preprocess_fingerprint, sample_key):
        identity = f"{backbone_digest}:{preprocess_fingerprint}:{sample_key}"
        key = hashlib.sha256(identity.encode()).hexdigest()
        return self.directory / key[:2] / f"{key}.pt"

    def load(self, backbone_digest, preprocess_fingerprint, sample_key):
        path = self.path_for(backbone_digest, preprocess_fingerprint, sample_key)
        if not path.is_file():
            return None
        try:
            value = torch.load(path, map_location="cpu", weights_only=True)
        except (OSError, RuntimeError, ValueError, EOFError, pickle.UnpicklingError):
            return None
        if not isinstance(value, torch.Tensor) or value.ndim != 2 or value.shape[0] == 0:
            return None
        return value

    def save(self, backbone_digest, preprocess_fingerprint, sample_key, features):
        path = self.path_for(backbone_digest, preprocess_fingerprint, sample_key)
        path.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(dir=path.parent, suffix=".pt", delete=False) as handle:
            temporary = Path(handle.name)
        try:
            torch.save(features.detach().cpu().contiguous(), temporary)
            os.replace(temporary, path)
        finally:
            temporary.unlink(missing_ok=True)


class OfflineFeatureStore:
    """Versioned per-audio staging records used for extraction and migration.

    Paths are indexed by the resolved source path, not a caption or waveform hash.
    This lets an offline dataset find a record without decoding or preprocessing
    audio. Source size/mtime are recorded at extraction for provenance; loading
    never probes the source, which may be unavailable during offline training.
    """

    schema_version = 1

    def __init__(self, root):
        self.root = Path(root).expanduser()

    @staticmethod
    def extraction_settings(config, *, legacy_checkpoint_stats=False):
        """Describe the extraction contract without accessing model or audio files."""
        args = config["audio_encoder_args"]
        audio = resolve_audio_args(config)
        arch = args["model_arch"]
        checkpoint = (
            Path(args["checkpoint_path"]).expanduser().resolve()
            if arch == "beats" and args.get("checkpoint_path") else None
        )
        model_name, revision = resolve_encoder_model(arch, args.get("model_name"), args.get("revision"))
        settings = {
            "schema": OfflineFeatureStore.schema_version,
            "arch": arch,
            "model_name": model_name,
            "revision": revision,
            "checkpoint_path": str(checkpoint) if checkpoint else None,
            "beats_window_seconds": args.get("beats_window_seconds"),
            "sample_rate": audio["sr"],
            "max_duration_seconds": audio.get("max_duration_seconds"),
            "mono": audio.get("mono", True),
            "frontend_contract": "audio-preprocessing-v1",
        }
        if arch == "beats":
            sha256 = checkpoint_checksum(args.get("checkpoint_sha256"))
            if checkpoint is None:
                if sha256 is not None and sha256 != BEATS_CHECKPOINT.sha256:
                    raise ValueError("A non-default BEATs SHA-256 requires an explicit checkpoint_path.")
                settings["artifacts_sha256"] = {
                    entry.path.name: entry.sha256
                    for entry in (*BEATS_SOURCE_ARTIFACTS, BEATS_CHECKPOINT)
                }
            elif sha256 is not None:
                settings["checkpoint_sha256"] = sha256
        elif is_managed_hub_model(arch, model_name, revision):
            settings["artifacts_sha256"] = {
                entry.path.name: entry.sha256 for entry in ENCODER_ARTIFACTS[arch]
            }
        if legacy_checkpoint_stats:
            # Old extraction records hashed these values. Only migration uses
            # them; ordinary offline training never probes the checkpoint.
            checkpoint_stat = checkpoint.stat() if checkpoint and checkpoint.is_file() else None
            settings["checkpoint_size"] = checkpoint_stat.st_size if checkpoint_stat else None
            settings["checkpoint_mtime_ns"] = (
                checkpoint_stat.st_mtime_ns if checkpoint_stat else None
            )
        return settings

    @staticmethod
    def identity_from_config(config, *, legacy_checkpoint_stats=False):
        settings = OfflineFeatureStore.extraction_settings(
            config, legacy_checkpoint_stats=legacy_checkpoint_stats,
        )
        return hashlib.sha256(json.dumps(settings, sort_keys=True).encode()).hexdigest()

    @staticmethod
    def _source(audio_path):
        source = Path(audio_path).expanduser().resolve(strict=True)
        stat = source.stat()
        if not source.is_file():
            raise FileNotFoundError(source)
        return source, stat

    def path_for(self, encoder, split, audio_path):
        if encoder not in ("clap", "dasheng", "beats"):
            raise ValueError(f"Unknown audio encoder {encoder!r}.")
        if split not in ("development", "validation", "evaluation"):
            raise ValueError(f"Unknown audio split {split!r}.")
        source = Path(audio_path).expanduser().resolve()
        key = hashlib.sha256(os.path.normcase(str(source)).encode()).hexdigest()
        return self.root / encoder / split / key[:2] / f"{key}.pt"

    def load(self, encoder, split, audio_path, identity, expected_dim=None, *, legacy_identity=None):
        """Return a validated record without accessing its source audio."""
        path = self.path_for(encoder, split, audio_path)
        if not path.is_file():
            return None
        try:
            record = torch.load(path, map_location="cpu", weights_only=True)
        except (OSError, RuntimeError, ValueError, EOFError, pickle.UnpicklingError):
            return None
        if not isinstance(record, dict):
            return None
        if any((
            record.get("schema_version") != self.schema_version,
            record.get("encoder") != encoder,
            record.get("split") != split,
            record.get("source_path") != str(Path(audio_path).expanduser().resolve()),
            not isinstance(record.get("source_size"), int),
            not isinstance(record.get("source_mtime_ns"), int),
            record.get("identity") not in ((identity,) if legacy_identity is None
                                           else (identity, legacy_identity)),
        )):
            return None
        features = record.get("features")
        metadata = record.get("metadata")
        if (
            not isinstance(features, torch.Tensor)
            or features.ndim != 2
            or features.shape[0] == 0
            or features.shape[1] == 0
            or not features.is_floating_point()
            or not torch.isfinite(features).all()
            or (expected_dim is not None and features.shape[1] != expected_dim)
            or not isinstance(metadata, dict)
            or metadata.get("num_tokens") != features.shape[0]
            or metadata.get("embedding_dim") != features.shape[1]
        ):
            return None
        return record

    def require(self, encoder, split, audio_path, identity, expected_dim=None, *, legacy_identity=None):
        record = self.load(
            encoder, split, audio_path, identity, expected_dim, legacy_identity=legacy_identity,
        )
        if record is None:
            path = self.path_for(encoder, split, audio_path)
            raise FileNotFoundError(
                f"Missing, stale, or invalid {encoder} offline feature: {path} "
                f"(source: {audio_path}). Run python -m tools.cache_audio_features "
                f"--encoder {encoder} --split {split} before training."
            )
        return record

    def save(self, encoder, split, audio_path, features, metadata, identity, dtype=torch.float32):
        if not isinstance(features, torch.Tensor) or features.ndim != 2:
            raise ValueError("Offline features must be a [tokens, channels] Tensor.")
        if not features.shape[0] or not features.shape[1] or not torch.isfinite(features).all():
            raise ValueError("Offline features must be nonempty and finite.")
        if dtype not in (torch.float32, torch.float16, torch.bfloat16):
            raise ValueError("Storage dtype must be float32, float16, or bfloat16.")
        source, stat = self._source(audio_path)
        path = self.path_for(encoder, split, audio_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        metadata = dict(metadata)
        metadata["num_tokens"] = int(features.shape[0])
        metadata["embedding_dim"] = int(features.shape[1])
        metadata["storage_dtype"] = str(dtype)
        record = {
            "schema_version": self.schema_version,
            "encoder": encoder,
            "split": split,
            "source_path": str(source),
            "source_size": stat.st_size,
            "source_mtime_ns": stat.st_mtime_ns,
            "identity": identity,
            "features": features.detach().to(device="cpu", dtype=dtype).contiguous(),
            "metadata": metadata,
        }
        with tempfile.NamedTemporaryFile(dir=path.parent, suffix=".pt", delete=False) as handle:
            temporary = Path(handle.name)
        try:
            torch.save(record, temporary)
            os.replace(temporary, path)
        finally:
            temporary.unlink(missing_ok=True)
        return path
