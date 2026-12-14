"""Upgrade the audited pre-pinning Clotho caches without re-extracting audio."""

import argparse
import hashlib
from importlib.metadata import version
import json
import os
from pathlib import Path
from uuid import uuid4

import numpy as np
from ruamel.yaml import YAML
import torch

from models.consolidated_features import ConsolidatedFeatureStore, ConsolidatedSplit, _audio_id, _check_archive
from models.feature_cache import OfflineFeatureStore
from models.pretrained_resources import BEATS_CHECKPOINT, ENCODER_ARTIFACTS
from tools.cache_audio_features import SPLITS, _paths_for_split


PROJECT_ROOT = Path(__file__).resolve().parents[1]
# This is a release-specific migration, not a general permission to relabel
# unknown caches. See ENCODER_MIGRATION.md for how these values were verified.
AUDITED_CODE = {
    "models/audio_encoder.py": "c108019e9581507291a4481e7d500952edc7680872ac5a78e2162c765301e8ed",
    "models/beats_loader.py": "2a86f09a525374be42f3faf74e9ad1c6f2b24b1369508c195c1864fab5de253c",
    "data_handling/audio_preprocessing.py": "3bb6b0cdd5887f5a5c7ce3d072b3485822fded314a32eccfe47530d50ddf54fa",
    "data_handling/caption_dataset.py": "d1edfdec8c49b81db5df8339c063dd078ee1d4a546d3f15a94cba977faf5518b",
}
AUDITED_VERSIONS = {
    "torch": "2.11.0+cu128", "torchaudio": "2.11.0+cu128", "transformers": "4.55.4",
    "numpy": "2.5.5", "soundfile": "0.14.0", "einops": "0.8.2", "torchcodec": "1.0.0",
}
AUDITED_IDENTITIES = {
    "clap": "639511f74d2dcd3418e7ffd535f32b050e89390ed46417bc2e6cac4c099634a3",
    "dasheng": "7cf7c1547f58638c2677146fe34d32c157515abf946d62eb85e2e5ec64ed0f1b",
    "beats": "028ceb41449b9d9c4900c73a3e33b8cc57863a30190b217acb3e0e3a46909086",
}
HISTORICAL_DIGESTS = {
    # Ordered pair: historical backbone digest, historical frontend fingerprint.
    "clap": (
        "00bd1b1116939781b1e21e7876526a9bcafee775508ace4adf171816f6918385",
        "10a9d367c6f47c68f72744681e04478d849c9b1a7f3d5261e4c0025564334c1b",
    ),
    "dasheng": (
        "84dbe2a70d916bfd60aab894911e844060bdf0881590a3930c683baebc9c640a",
        "93ea198d9bafa334a8d3411ab99d460310a2193f63193ed1895b8c4070aba37a",
    ),
    "beats": (
        "a5c5eafb30fa6df96dd6da407c1458e1fda3f577c76bbbae0b203dafd284861a",
        "7de09e007b26cb96c7ee09cdfe2f5a4ca8ae77e70fafea8838e4828eabe6ad92",
    ),
}
WINDOW_GEOMETRY = {
    # Native frontend window size, frequency patches per time step, patch size.
    "clap": (480000, 8, None),
    "dasheng": (1008, 1, 4),
    "beats": (None, 8, 16),
}


def _check_audited_code():
    for relative, expected in AUDITED_CODE.items():
        data = (PROJECT_ROOT / relative).read_bytes().replace(b"\r\n", b"\n")
        if hashlib.sha256(data).hexdigest() != expected:
            raise ValueError(f"{relative} has changed since the migration audit; re-audit before migrating.")
    for package, expected in AUDITED_VERSIONS.items():
        if version(package) != expected:
            raise ValueError(f"{package} must match the audited version {expected}; run uv sync --locked.")


def _historical_identity(extraction):
    settings = dict(extraction)
    settings.pop("artifacts_sha256")
    settings["revision"] = None
    if settings["arch"] == "beats":
        # The original recipe used the official checkpoint as an explicit path.
        settings["checkpoint_path"] = str(BEATS_CHECKPOINT.path.resolve())
    return hashlib.sha256(json.dumps(settings, sort_keys=True).encode()).hexdigest()


def _feature_sha256(features, *, check_finite=False):
    digest = hashlib.sha256()
    for rows in features.split(4096):
        values = rows.numpy()
        if check_finite and not np.isfinite(values).all():
            raise ValueError("Historical feature tensor contains non-finite values.")
        digest.update(memoryview(values).cast("B"))
    return digest.hexdigest()


def _valid_window_geometry(metadata, encoder):
    window_size, patches, patch_size = WINDOW_GEOMETRY[encoder]
    windows = metadata.get("windows")
    if (
        metadata.get("encoder") != encoder
        or metadata.get("feature_dim") != 768
        or metadata.get("window_size") != window_size
        or metadata.get("flatten_order") != "time_major_frequency_minor"
        or not isinstance(windows, list) or not windows
    ):
        return False
    offset = 0
    for index, window in enumerate(windows):
        if not isinstance(window, dict):
            return False
        valid = window.get("valid_time_patches")
        total = window.get("time_patches")
        units = window.get("valid_units")
        if (
            type(valid) is not int or type(total) is not int or type(units) is not int
            or not 0 < valid <= total or units <= 0
            or window.get("window_index") != index
            or window.get("first_token") != offset
            or window.get("num_tokens") != valid * patches
            or window.get("frequency_patches") != patches
            or window.get("patch_size") != patch_size
        ):
            return False
        offset += valid * patches
    return offset == metadata["num_tokens"]


def migrate_split(source, destination, encoder, split, paths, identity, extraction):
    """Authenticate source evidence and atomically publish a verified new file."""
    target = destination.path_for(encoder, split)
    if target.exists():
        raise FileExistsError(f"Will not replace existing archive {target}.")
    original = source.path_for(encoder, split)
    old_identity = _historical_identity(extraction)
    _check_archive(original)
    historical = source.open(encoder, split, old_identity)
    payload = historical._payload.copy()
    if payload["features"].dtype != torch.float32 or historical.feature_dim != 768:
        raise ValueError(f"{original}: expected audited FP32 width 768.")
    if historical.frequency_patches != (8 if encoder == "clap" else 1):
        raise ValueError(f"{original}: frequency patch layout does not match.")
    if set(payload["audio_ids"]) != {_audio_id(path) for path in paths}:
        raise ValueError(f"{original}: audio IDs do not match the configured caption CSV.")
    if not payload["attention_mask"].all():
        raise ValueError(f"{original}: the historical format must contain only valid tokens.")

    migrated_records = []
    for audio_id, record in zip(payload["audio_ids"], payload["records"]):
        metadata = record["metadata"]
        fingerprints = metadata.get("backbone_digest"), metadata.get("preprocess_fingerprint")
        waveform = metadata.get("waveform_sha256")
        if (
            record.get("schema_version") != OfflineFeatureStore.schema_version
            or not isinstance(record.get("source_path"), str)
            or _audio_id(record["source_path"]) != audio_id
            or not isinstance(record.get("source_size"), int)
            or not isinstance(record.get("source_mtime_ns"), int)
            or not isinstance(waveform, str) or len(waveform) != 64
            or any(char not in "0123456789abcdef" for char in waveform)
            or fingerprints != HISTORICAL_DIGESTS[encoder]
        ):
            raise ValueError(f"{original}: unauthenticated historical record for {audio_id!r}.")
        if not _valid_window_geometry(metadata, encoder):
            raise ValueError(f"{original}: invalid historical window geometry for {audio_id!r}.")
        migrated_records.append({**record, "identity": identity})

    features = payload["features"]
    tensor_sha256 = _feature_sha256(features, check_finite=True)
    payload.update(
        generation=uuid4().hex,
        identity=identity,
        records=migrated_records,
        offsets=torch.tensor(historical._offsets, dtype=torch.int64),
        migration={
            "audit": "pre-pinning-clotho-v1",
            "source_generation": payload["generation"],
            "source_identity": old_identity,
            "compatible_extraction": extraction,
            "features_sha256": tensor_sha256,
        },
    )
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_name(f".{split}-{payload['generation']}.pt.tmp")
    with temporary.open("xb"):
        pass
    try:
        torch.save(payload, temporary)
        _check_archive(temporary)
        checked = ConsolidatedSplit(temporary, encoder, split, identity, "mmap", False)
        try:
            if (
                _feature_sha256(checked._payload["features"]) != tensor_sha256
                or not torch.equal(checked._payload["attention_mask"], payload["attention_mask"])
                or checked._offsets != historical._offsets
                or checked._payload["audio_ids"] != payload["audio_ids"]
                or checked._payload["records"] != migrated_records
                or checked._payload["migration"] != payload["migration"]
            ):
                raise ValueError(f"{temporary}: repacked content does not match the verified source.")
        finally:
            del checked  # Release the mapping before publication on Windows.
        # Both paths are siblings. Unlike replace(), link() cannot clobber a
        # file concurrently published by another process.
        os.link(temporary, target)
    finally:
        temporary.unlink(missing_ok=True)
    return target, tensor_sha256


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-cache-dir", required=True)
    parser.add_argument("--cache-dir", required=True, help="Separate destination; originals are never replaced")
    parser.add_argument("--encoder", action="append", choices=tuple(AUDITED_IDENTITIES))
    parser.add_argument("--split", action="append", choices=tuple(SPLITS))
    args = parser.parse_args(argv)

    source = ConsolidatedFeatureStore(args.source_cache_dir)
    destination = ConsolidatedFeatureStore(args.cache_dir)
    if source.root.resolve() == destination.root.resolve():
        parser.error("--cache-dir must be different from --source-cache-dir")

    try:
        _check_audited_code()
        with (PROJECT_ROOT / "settings" / "settings.yaml").open(encoding="utf-8") as stream:
            config = YAML(typ="safe", pure=True).load(stream)
        for encoder in dict.fromkeys(args.encoder or AUDITED_IDENTITIES):
            config["audio_encoder_args"]["model_arch"] = encoder
            identity = OfflineFeatureStore.identity_from_config(config)
            if identity != AUDITED_IDENTITIES[encoder]:
                raise ValueError(f"{encoder}: current extraction settings differ from the audited defaults.")
            for artifact in ENCODER_ARTIFACTS[encoder]:
                status = artifact.status()
                if status != "available":
                    raise ValueError(f"{status}: {artifact.path}; verify with tools.setup_audio_encoders --check.")
            extraction = OfflineFeatureStore.extraction_settings(config)
            for split in dict.fromkeys(args.split or SPLITS):
                paths = _paths_for_split(config, split)
                print(f"[{encoder}/{split}] checking and repacking {len(paths)} clips", flush=True)
                target, digest = migrate_split(source, destination, encoder, split, paths, identity, extraction)
                print(f"[{encoder}/{split}] verified {target} (feature SHA-256 {digest})", flush=True)
    except (OSError, ValueError) as error:
        parser.exit(1, f"Cannot migrate offline features: {error}\n")


if __name__ == "__main__":
    main()
