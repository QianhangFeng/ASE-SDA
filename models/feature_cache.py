"""Persistent cache for frozen, unprojected audio backbone features."""

import hashlib
import inspect
import os
import pickle
import tempfile
from pathlib import Path

import torch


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
