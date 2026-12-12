"""Offset-indexed offline audio features, one PyTorch archive per encoder/split."""

import os
import pickle
import shutil
import tempfile
import uuid
import zipfile
from contextlib import ExitStack
from itertools import islice
from pathlib import Path

import torch

from models.encoder_specs import encoder_spec


FORMAT_VERSION = 1
SUPPORTED_DTYPES = (torch.float32, torch.float16, torch.bfloat16)


def _audio_id(path):
    # Audio lookup must not stat the original WAV, even on Windows. Record the
    # configured path for lookup and keep the original resolved source as provenance.
    return os.path.normcase(os.path.abspath(Path(path).expanduser()))


def _check_archive(path):
    """Read ZIP members in bounded chunks so damaged tensor bytes cannot migrate."""
    try:
        with zipfile.ZipFile(path) as archive:
            bad = archive.testzip()
            if bad is not None:
                raise ValueError(f"damaged ZIP member {bad!r}")
    except (OSError, RuntimeError, ValueError, EOFError, zipfile.BadZipFile) as exc:
        raise ValueError(f"Invalid offline feature archive {path}: {exc}") from exc


def _frequency_patches(encoder, features, metadata):
    if encoder != "clap":
        return 1  # BEATs frequency patches remain separate tokens downstream.
    windows = metadata.get("windows", [])
    if not windows or not all(isinstance(window, dict) for window in windows):
        raise ValueError("CLAP records require window frequency geometry.")
    patches = windows[0].get("frequency_patches")
    if (
        not isinstance(patches, int) or patches <= 0 or features.shape[0] % patches
        or any(window.get("frequency_patches") != patches for window in windows)
    ):
        raise ValueError("Invalid CLAP window frequency geometry.")
    return patches


class ConsolidatedFeatureStore:
    def __init__(self, root):
        self.root = Path(root).expanduser().absolute()

    def path_for(self, encoder, split):
        encoder_spec(encoder)
        if split not in ("development", "validation", "evaluation"):
            raise ValueError(f"Unknown audio split {split!r}.")
        return self.root / encoder / f"{split}.pt"

    def open(self, encoder, split, identity, loading="mmap", share_memory=False):
        return ConsolidatedSplit(
            self.path_for(encoder, split), encoder, split, identity, loading, share_memory,
        )

    def consolidate(self, encoder, split, paths, identity, legacy_store, *, legacy_identity=None,
                    verify_samples=0):
        """Publish a complete set atomically, buffering only one clip's features."""
        target = self.path_for(encoder, split)
        target.parent.mkdir(parents=True, exist_ok=True)
        sources = {_audio_id(path): path for path in paths}
        if not sources:
            raise ValueError(f"Cannot consolidate an empty {encoder}/{split} split.")

        payload = {
            "format_version": FORMAT_VERSION, "generation": uuid.uuid4().hex,
            "encoder": encoder, "split": split, "identity": identity,
            "audio_ids": list(sources), "records": [],
        }
        offsets = [0]
        with tempfile.TemporaryDirectory(prefix=f".{split}-", dir=target.parent) as directory, ExitStack() as cleanup:
            raw_path = Path(directory) / "features.bin"
            with raw_path.open("wb") as raw_file:
                contract = None
                for source in sources.values():
                    legacy_path = legacy_store.path_for(encoder, split, source)
                    if legacy_path.is_file():
                        _check_archive(legacy_path)
                    record = legacy_store.require(
                        encoder, split, source, identity, legacy_identity=legacy_identity,
                    )
                    if record["identity"] != identity:
                        record["legacy_identity"] = record["identity"]
                        record["identity"] = identity
                    features = record.pop("features").contiguous()
                    metadata = record["metadata"]
                    frequency_patches = _frequency_patches(encoder, features, metadata)
                    width, dtype = features.shape[1], features.dtype
                    if dtype not in SUPPORTED_DTYPES or metadata.get("storage_dtype") != str(dtype):
                        raise ValueError(f"Unsupported or inconsistent offline precision: {legacy_path}")
                    current = (
                        width, dtype, frequency_patches, metadata.get("backbone_digest"),
                        metadata.get("preprocess_fingerprint"),
                    )
                    if contract is None:
                        contract = current
                    elif current != contract:
                        raise ValueError(
                            f"Conflicting feature width, precision, geometry, backbone or "
                            f"preprocessing metadata in {legacy_path}; re-extract this split."
                        )
                    # Write the original bytes, including BF16 (not a NumPy dtype).
                    features.view(torch.uint8).numpy().tofile(raw_file)
                    offsets.append(offsets[-1] + features.shape[0])
                    payload["records"].append(record)

            # torch.save streams CPU storages; mapping the staging tensor avoids
            # allocating the split in RAM. All stored tokens are native valid ones.
            tokens = offsets[-1]
            payload["frequency_patches"] = frequency_patches
            payload["offsets"] = torch.tensor(offsets, dtype=torch.int64)
            payload["attention_mask"] = torch.ones(tokens, dtype=torch.bool)
            payload["features"] = torch.from_file(
                str(raw_path), size=tokens * width, dtype=dtype,
            ).reshape(tokens, width)
            # A standard sibling file inherits the destination directory's ACL.
            # A private Python TemporaryDirectory can otherwise leave the
            # published archive inaccessible outside the extractor on Windows.
            staged = target.with_name(f".{split}-{payload['generation']}.pt.tmp")
            with staged.open("xb"):
                pass
            cleanup.callback(staged.unlink, missing_ok=True)
            try:
                torch.save(payload, staged)
            finally:
                # Windows cannot remove even a temporary mapped file until unmapped.
                del payload["features"]
            _check_archive(staged)
            checked = ConsolidatedSplit(staged, encoder, split, identity, "mmap", False)
            try:
                for index, source in enumerate(islice(sources.values(), verify_samples)):
                    original = legacy_store.require(
                        encoder, split, source, identity, legacy_identity=legacy_identity,
                    )
                    packed_bytes = checked[index]["features"].view(torch.uint8)
                    identical = torch.equal(packed_bytes, original["features"].contiguous().view(torch.uint8))
                    del packed_bytes
                    if not identical:
                        raise ValueError(f"Consolidated features do not match the staged record for {source!r}.")
            finally:
                del checked
            os.replace(staged, target)
        return target


class ConsolidatedSplit:
    """Read-only views into a file mapping or a preloaded CPU tensor."""

    def __init__(self, path, encoder, split, identity, loading, share_memory):
        if loading not in ("mmap", "preload"):
            raise ValueError("audio_encoder_args.offline_loading must be 'mmap' or 'preload'.")
        self.path = path
        self.encoder = encoder
        self.split = split
        self.identity = identity
        self.loading = loading
        self._generation = None
        self._payload = None
        self._read(shared=loading == "preload" and share_memory)

    def _read(self, shared=False):
        if not self.path.is_file():
            raise FileNotFoundError(
                f"Missing consolidated offline {self.encoder} cache: {self.path}. "
                f"Run tools.cache_audio_features --encoder {self.encoder} --split {self.split} "
                f"with --cache-dir, and use --migrate-only if per-audio records already exist."
            )
        try:
            if shared:
                # Copy directly from file-backed pages into shared memory when
                # supported, without a second private heap copy of the split.
                try:
                    payload = torch.load(self.path, map_location="cpu", weights_only=True, mmap=True)
                except RuntimeError as exc:
                    if "mmap" not in str(exc).lower():
                        raise
                    payload = torch.load(self.path, map_location="cpu", weights_only=True, mmap=False)
            else:
                payload = torch.load(
                    self.path, map_location="cpu", weights_only=True, mmap=self.loading == "mmap",
                )
            self._validate(payload)
        except (OSError, RuntimeError, ValueError, TypeError, EOFError, pickle.UnpicklingError) as exc:
            raise ValueError(
                f"Invalid or incompatible consolidated offline {self.encoder} cache: "
                f"{self.path} ({exc}). Verify settings and rebuild the split; if native memory "
                "mapping is unavailable, select offline_loading=preload with num_workers=0."
            ) from exc

        if shared:
            values = (payload["features"], payload["attention_mask"])
            shared_dir = Path("/dev/shm")
            needed = sum(value.nbytes for value in values)
            if shared_dir.is_dir() and shutil.disk_usage(shared_dir).free < needed:
                raise RuntimeError(
                    f"Not enough shared CPU memory for {self.path} ({needed:,} bytes). "
                    "Use mmap loading, set num_workers=0, or increase /dev/shm."
                )
            try:
                for value in values:
                    value.share_memory_()
            except RuntimeError as exc:
                raise RuntimeError(
                    f"Could not preload {self.path} into shared CPU memory. "
                    "Use mmap loading or set num_workers=0."
                ) from exc

        self._payload = payload
        self._generation = payload["generation"]
        self._index = {key: index for index, key in enumerate(payload["audio_ids"])}
        self._offsets = payload.pop("offsets").tolist()
        self.dtype = payload["features"].dtype
        self.feature_dim = payload["features"].shape[1]
        self.frequency_patches = payload["frequency_patches"]

    def _validate(self, payload):
        if not isinstance(payload, dict) or any((
            payload.get("format_version") != FORMAT_VERSION,
            payload.get("encoder") != self.encoder,
            payload.get("split") != self.split,
            payload.get("identity") != self.identity,
            not isinstance(payload.get("generation"), str),
        )):
            raise ValueError("Encoder, format, split or extraction settings do not match.")
        if self._generation is not None and payload["generation"] != self._generation:
            raise ValueError("The archive was replaced after dataset initialization; restart training.")

        features = payload.get("features")
        mask = payload.get("attention_mask")
        offsets = payload.get("offsets")
        ids = payload.get("audio_ids")
        records = payload.get("records")
        patches = payload.get("frequency_patches")
        if (
            not isinstance(features, torch.Tensor) or features.ndim != 2 or not all(features.shape)
            or features.dtype not in SUPPORTED_DTYPES or not features.is_contiguous()
            or not isinstance(mask, torch.Tensor) or mask.dtype != torch.bool
            or mask.shape != features.shape[:1] or not mask.is_contiguous()
            or not isinstance(ids, list) or not ids or not all(isinstance(key, str) for key in ids)
            or len(set(ids)) != len(ids)
            or not isinstance(records, list) or len(records) != len(ids)
            or not isinstance(offsets, torch.Tensor) or offsets.dtype != torch.int64
            or offsets.shape != (len(ids) + 1,) or offsets[0] != 0
            or offsets[-1] != len(features) or torch.any(offsets[1:] <= offsets[:-1])
            or not isinstance(patches, int) or patches <= 0
            or torch.any((offsets[1:] - offsets[:-1]) % patches != 0)
        ):
            raise ValueError("Invalid consolidated tensors, feature indices or offsets.")

        lengths = (offsets[1:] - offsets[:-1]).tolist()
        for record, length in zip(records, lengths):
            metadata = record.get("metadata") if isinstance(record, dict) else None
            if (
                not isinstance(metadata, dict)
                or record.get("encoder") != self.encoder or record.get("split") != self.split
                or record.get("identity") != self.identity
                or metadata.get("num_tokens") != length
                or metadata.get("embedding_dim") != features.shape[1]
                or metadata.get("storage_dtype") != str(features.dtype)
            ):
                raise ValueError("Invalid per-audio metadata in consolidated cache.")

    def __getstate__(self):
        state = self.__dict__.copy()
        if self.loading == "mmap":
            # Windows spawn must reopen the mapping instead of pickling tensor
            # bytes. Workers receive the selected caption/record indices only.
            for attr in ("_payload", "_index", "_offsets"):
                state[attr] = None
        return state

    def __len__(self):
        if self._payload is None:
            self._read()
        return len(self._index)

    def index_for(self, path):
        if self._payload is None:
            self._read()
        return self._index.get(_audio_id(path))

    def __getitem__(self, index):
        if self._payload is None:
            self._read()
        if not 0 <= index < len(self._index):
            raise IndexError(index)
        start, end = self._offsets[index:index + 2]
        return {
            **self._payload["records"][index],
            "features": self._payload["features"][start:end],
            "attention_mask": self._payload["attention_mask"][start:end],
        }
