"""Extract or migrate one consolidated feature archive per encoder/Clotho split.

Run with ``python -m tools.cache_audio_features --cache-dir /path/to/cache``.
By default this visits all three encoders and development, validation, evaluation.
Use --encoder and --split to select individual jobs; --limit is useful for a
small preflight before a full run. Completed staging records are skipped before
audio decoding. --migrate-only consolidates existing records without an encoder.
--check verifies published caches without reading or downloading audio resources.
"""

import argparse
import copy
import json
import statistics
import time
import traceback

import torch
from ruamel.yaml import YAML
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset

from data_handling.audio_preprocessing import AudioCollator
from data_handling.caption_dataset import AudioCaptionDataset, resample
from data_handling.data_paths import resolve_clotho_paths
from models.audio_encoder import AudioEncoderModel
from models.audio_encoder_config import AudioEncoderConfig
from models.consolidated_features import ConsolidatedFeatureStore, _check_archive
from models.encoder_specs import ENCODER_SPECS, resolve_audio_args
from models.feature_cache import FeatureCache, OfflineFeatureStore
from tools.resource_download import file_digest


SPLITS = {"development": "train", "validation": "val", "evaluation": "test"}
DTYPES = {"fp32": torch.float32, "fp16": torch.float16, "bf16": torch.bfloat16}


class UniqueAudioDataset(Dataset):
    """Decode each distinct path once, returning errors instead of losing paths."""

    def __init__(self, paths, audio_args):
        self.paths = list(paths)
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
        except (ValueError, RuntimeError, OSError) as exc:
            return None, "", path, f"{type(exc).__name__}: {exc}"
        return waveform, "", path, waveform.numel()


class ExtractionCollator:
    def __init__(self, config):
        self.audio_collator = AudioCollator(config)

    def __call__(self, batch):
        errors = [(path, error) for waveform, _, path, error in batch if waveform is None]
        valid = [item for item in batch if item[0] is not None]
        if not valid:
            return None, [], errors
        try:
            audio_batch, _, paths = self.audio_collator(valid)
            audio_batch["preprocess_recipe"] = self.audio_collator.preprocessor.recipe
            return audio_batch, paths, errors
        except Exception as exc:
            # An individual short/broken waveform must not discard the rest of
            # a batch. Isolate preprocessing errors, then combine good inputs.
            errors.append(("<batch>", f"{type(exc).__name__}: {exc}; retrying individually"))
        parts, paths = [], []
        for item in valid:
            try:
                audio_batch, _, names = self.audio_collator([item])
                parts.append(audio_batch)
                paths.extend(names)
            except Exception as exc:
                errors.append((item[2], f"{type(exc).__name__}: {exc}"))
        if not parts:
            return None, [], errors
        names = parts[0]["inputs"].keys()
        max_frames = max(part["inputs"]["input_values"].shape[1] for part in parts) \
            if self.audio_collator.preprocessor.arch == "beats" else None
        inputs = {}
        for name in names:
            values = [part["inputs"][name] for part in parts]
            if name == "input_values" and max_frames is not None:
                values = [F.pad(value, (0, 0, 0, max_frames - value.shape[1]))
                          for value in values]
            inputs[name] = torch.cat(values, dim=0)
        merged = {
            "inputs": inputs,
            "owners": [i for i, part in enumerate(parts) for _ in part["owners"]],
            "valid_units": [unit for part in parts for unit in part["valid_units"]],
            "sample_keys": [part["sample_keys"][0] for part in parts],
            "preprocess_fingerprint": parts[0]["preprocess_fingerprint"],
            "preprocess_recipe": self.audio_collator.preprocessor.recipe,
            "window_size": parts[0]["window_size"],
        }
        return merged, paths, errors


def _single_audio_batch(audio_batch, index):
    """Isolate one source on a failed batch to report/retry it independently."""
    rows = [row for row, owner in enumerate(audio_batch["owners"]) if owner == index]
    return {
        "inputs": {key: value[rows] for key, value in audio_batch["inputs"].items()},
        "owners": [0] * len(rows),
        "valid_units": [audio_batch["valid_units"][row] for row in rows],
        "sample_keys": [audio_batch["sample_keys"][index]],
        "preprocess_fingerprint": audio_batch["preprocess_fingerprint"],
        "window_size": audio_batch["window_size"],
    }


def _summarize(encoder, split, counts, dimensions, sizes, skipped, written, failed, elapsed):
    if counts:
        ordered = sorted(counts)
        percentile_95 = ordered[int(0.95 * (len(ordered) - 1))]
        dims = ", ".join(str(dim) for dim in sorted(set(dimensions)))
        print(
            f"[{encoder}/{split}] records={len(counts)}, skipped={skipped}, "
            f"written={written}, failed={failed}, tokens min/median/p95/max="
            f"{ordered[0]}/{statistics.median(ordered):g}/{percentile_95}/{ordered[-1]}, "
            f"embedding_dim={dims}, cache total={sum(sizes) / (1024 ** 2):.2f} MiB, "
            f"file min/median/max={min(sizes)}/{statistics.median(sizes):g}/{max(sizes)} bytes, "
            f"elapsed={elapsed:.1f}s",
            flush=True,
        )
    else:
        print(
            f"[{encoder}/{split}] no valid records; failed={failed}, elapsed={elapsed:.1f}s",
            flush=True,
        )


def _paths_for_split(config, split):
    audio_args = resolve_clotho_paths(resolve_audio_args(config))
    dataset = AudioCaptionDataset(audio_args, "Clotho", split=SPLITS[split])
    return sorted(set(dataset.wav_paths))


def _save_record(store, encoder_name, split, path, features, metadata, identity,
                 dtype, backbone_digest, preprocess_fingerprint, sample_key, verify):
    metadata = dict(metadata)
    metadata["backbone_digest"] = backbone_digest
    metadata["preprocess_fingerprint"] = preprocess_fingerprint
    metadata["waveform_sha256"] = sample_key
    output_path = store.save(
        encoder_name, split, path, features, metadata, identity, dtype=dtype
    )
    if verify:
        record = store.require(encoder_name, split, path, identity, features.shape[-1])
        torch.testing.assert_close(
            record["features"], features.detach().to(device="cpu", dtype=dtype),
            rtol=0, atol=0,
        )
    return output_path


def _publish(consolidated, store, encoder, split, paths, identity, args, legacy_identity=None):
    target = consolidated.consolidate(
        encoder, split, paths, identity, store, legacy_identity=legacy_identity,
        verify_samples=args.verify_samples,
    )
    print(f"[{encoder}/{split}] {len(paths)} audio records consolidated to {target}", flush=True)


def _check_cache(consolidated, encoder, split, paths, identity, args):
    target = consolidated.path_for(encoder, split)
    if not target.is_file():
        print(f"[{encoder}/{split}] missing: {target}", flush=True)
        return 1
    if args.check_crc:
        try:
            _check_archive(target)
        except ValueError as exc:
            print(f"[{encoder}/{split}] corrupted: {exc}", flush=True)
            return 1
    try:
        with torch.inference_mode():
            cached = consolidated.open(encoder, split, identity)
            if cached.dtype != DTYPES[args.storage_dtype]:
                raise ValueError(f"Storage precision is {cached.dtype}; expected {DTYPES[args.storage_dtype]}.")
            if len(cached) != len(paths) or any(cached.index_for(path) is None for path in paths):
                raise ValueError("Cache coverage does not match the requested caption CSV entries.")
    except (FileNotFoundError, ValueError) as exc:
        print(f"[{encoder}/{split}] incompatible: {exc}", flush=True)
        return 1
    print(f"[{encoder}/{split}] available: {target} ({len(paths)} entries; {cached.dtype})", flush=True)
    return 0


def run_job(config, encoder_name, split, args, store, consolidated, runtimes):
    started = time.perf_counter()
    config = copy.deepcopy(config)
    encoder_args = config["audio_encoder_args"]
    configured_encoder = encoder_args["model_arch"]
    encoder_args["model_arch"] = encoder_name
    if encoder_name != configured_encoder or (
        args.model_name and args.model_name != encoder_args.get("model_name")
    ):
        encoder_args["revision"] = None
    if args.model_name:
        encoder_args["model_name"] = args.model_name
    elif encoder_name != configured_encoder:
        encoder_args["model_name"] = None
    if args.revision:
        encoder_args["revision"] = args.revision
    if args.beats_checkpoint and encoder_name == "beats":
        if args.beats_checkpoint != encoder_args.get("checkpoint_path"):
            encoder_args["checkpoint_sha256"] = None
        encoder_args["checkpoint_path"] = args.beats_checkpoint
    if args.beats_checkpoint_sha256 and encoder_name == "beats":
        encoder_args["checkpoint_sha256"] = args.beats_checkpoint_sha256
    encoder_args["freeze"] = True
    encoder_args["cache_dir"] = None  # The old lazy online cache is separate.
    config["audio_args"] = resolve_audio_args(config)
    identity = store.identity_from_config(config)
    extraction = store.extraction_settings(config)
    paths = _paths_for_split(config, split)
    partial = args.limit is not None and args.limit < len(paths)
    if partial:
        paths = paths[:args.limit]
    if args.check:
        return _check_cache(consolidated, encoder_name, split, paths, identity, args)
    if partial:
        target = consolidated.path_for(encoder_name, split)
        if target.exists():
            with torch.inference_mode():
                existing = consolidated.open(encoder_name, split, identity)
                if len(existing) != len(paths) or any(existing.index_for(path) is None for path in paths):
                    raise ValueError(f"--limit would replace {target} with a partial split; use another --cache-dir.")
                del existing  # release the Windows mapping before publication

    if args.migrate_only:
        legacy_identity = store.identity_from_config(config, legacy_checkpoint_stats=True)
        _publish(consolidated, store, encoder_name, split, paths, identity, args, legacy_identity)
        return 0

    counts, dimensions, sizes = [], [], []
    pending = []
    for path in paths:
        record = None if args.overwrite else store.load(encoder_name, split, path, identity)
        if record is None or record["features"].dtype != DTYPES[args.storage_dtype]:
            pending.append(path)
        else:
            features = record["features"]
            counts.append(int(features.shape[0]))
            dimensions.append(int(features.shape[1]))
            sizes.append(store.path_for(encoder_name, split, path).stat().st_size)
    skipped = len(paths) - len(pending)
    print(
        f"[{encoder_name}/{split}] {len(paths)} unique audio files; "
        f"{skipped} cached, {len(pending)} pending",
        flush=True,
    )
    if not pending:
        _summarize(encoder_name, split, counts, dimensions, sizes, skipped, 0, 0,
                   time.perf_counter() - started)
        _publish(consolidated, store, encoder_name, split, paths, identity, args)
        return 0

    if encoder_name not in runtimes:
        model_config = AudioEncoderConfig(
            **encoder_args, audio_args=config["audio_args"],
            hidden_size=config["token_encoder_args"]["hidden_size"],
        )
        model = AudioEncoderModel(model_config).to(args.device).eval()
        checkpoint_digest = (
            file_digest(model.backend.checkpoint_path)
            if encoder_name == "beats" and model_config.checkpoint_path else None
        )
        runtimes[encoder_name] = (model, FeatureCache.backbone_digest(model.backend), checkpoint_digest)
    model, backbone_digest, checkpoint_digest = runtimes[encoder_name]
    if checkpoint_digest is not None:
        extraction["actual_checkpoint_sha256"] = checkpoint_digest
    loader = DataLoader(
        UniqueAudioDataset(pending, config["audio_args"]),
        batch_size=args.batch_size, num_workers=args.num_workers, shuffle=False,
        collate_fn=ExtractionCollator(config),
        persistent_workers=args.num_workers > 0,
    )
    written, failed, visited, verified = 0, 0, 0, 0
    with torch.inference_mode():
        for audio_batch, batch_paths, decode_errors in loader:
            for path, error in decode_errors:
                if path == "<batch>":
                    print(f"[{encoder_name}/{split}] WARNING {error}", flush=True)
                else:
                    failed += 1
                    visited += 1
                    print(f"[{encoder_name}/{split}] ERROR {path}: {error}", flush=True)
            if audio_batch is None:
                continue
            audio_batch["inputs"] = {
                key: value.to(args.device) for key, value in audio_batch["inputs"].items()
            }
            try:
                raw_features, raw_metadata = model.extract_raw(audio_batch)
                if len(raw_features) != len(batch_paths) or len(raw_metadata) != len(batch_paths):
                    raise RuntimeError("Backbone extraction returned the wrong number of clips.")
                extracted = list(zip(
                    batch_paths, raw_features, raw_metadata, audio_batch["sample_keys"]
                ))
            except Exception as exc:
                print(
                    f"[{encoder_name}/{split}] batch extraction failed ({exc}); "
                    "retrying sources separately.\n" + traceback.format_exc(),
                    flush=True,
                )
                extracted = []
                for index, path in enumerate(batch_paths):
                    try:
                        single = _single_audio_batch(audio_batch, index)
                        features, metadata = model.extract_raw(single)
                        extracted.append((
                            path, features[0], metadata[0], single["sample_keys"][0]
                        ))
                    except Exception as single_exc:
                        failed += 1
                        visited += 1
                        print(
                            f"[{encoder_name}/{split}] ERROR {path}: {single_exc}\n"
                            + traceback.format_exc(), flush=True,
                        )
            for path, features, metadata, sample_key in extracted:
                visited += 1
                try:
                    metadata["extraction"] = extraction
                    metadata["preprocessing"] = json.loads(audio_batch["preprocess_recipe"])
                    verify = verified < args.verify_samples
                    output_path = _save_record(
                        store, encoder_name, split, path, features, metadata, identity,
                        DTYPES[args.storage_dtype], backbone_digest,
                        audio_batch["preprocess_fingerprint"], sample_key, verify,
                    )
                    if verify:
                        verified += 1
                    counts.append(int(features.shape[0]))
                    dimensions.append(int(features.shape[1]))
                    sizes.append(output_path.stat().st_size)
                    if written == 0:
                        print(
                            f"[{encoder_name}/{split}] first raw shape="
                            f"{tuple(features.shape)}, flatten_order="
                            f"{metadata.get('flatten_order')}, "
                            f"window_geometry={metadata.get('windows', [])[:2]}",
                            flush=True,
                        )
                    written += 1
                except Exception as exc:
                    failed += 1
                    print(
                        f"[{encoder_name}/{split}] ERROR saving {path}: {exc}\n"
                        + traceback.format_exc(), flush=True,
                    )
            if visited == len(pending) or visited % args.progress_every < args.batch_size:
                elapsed = time.perf_counter() - started
                print(
                    f"[{encoder_name}/{split}] progress {visited}/{len(pending)} "
                    f"({100 * visited / len(pending):.1f}%), written={written}, "
                    f"failed={failed}, elapsed={elapsed:.1f}s",
                    flush=True,
                )
    _summarize(encoder_name, split, counts, dimensions, sizes, skipped, written, failed,
               time.perf_counter() - started)
    if not failed:
        _publish(consolidated, store, encoder_name, split, paths, identity, args)
    return failed


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="settings/settings.yaml")
    parser.add_argument("--cache-dir", required=True)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--migrate-only", action="store_true",
                      help="Consolidate existing per-audio files without running a backbone")
    mode.add_argument("--check", action="store_true",
                      help="Check published cache identity, coverage, and precision without writing")
    parser.add_argument("--check-crc", action="store_true",
                        help="Also read all cache bytes to verify archive checksums (with --check)")
    parser.add_argument("--legacy-cache-dir",
                        help="Existing per-audio cache root for migration (defaults to --cache-dir)")
    parser.add_argument("--dataset", choices=("clotho",), default="clotho")
    parser.add_argument("--encoder", action="append", choices=tuple(ENCODER_SPECS),
                        help="May be repeated; default is all three encoders")
    parser.add_argument("--split", action="append", choices=tuple(SPLITS),
                        help="May be repeated; default is all three Clotho splits")
    parser.add_argument("--model-name", help="Override Hugging Face model (single encoder only)")
    parser.add_argument("--revision", help="Override Hugging Face revision (single encoder only)")
    parser.add_argument("--beats-checkpoint", help="Override the managed BEATs checkpoint")
    parser.add_argument("--beats-checkpoint-sha256", help="Expected SHA-256 for an explicit BEATs checkpoint")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--storage-dtype", choices=tuple(DTYPES), default="fp32")
    parser.add_argument("--limit", type=int, help="At most N unique audio files per split")
    parser.add_argument("--progress-every", type=int, default=32)
    parser.add_argument("--verify-samples", type=int, default=2,
                        help="Compare this many newly extracted and consolidated records per job")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    if args.batch_size <= 0 or args.num_workers < 0 or args.progress_every <= 0:
        parser.error("batch-size and progress-every must be positive; num-workers nonnegative")
    if args.limit is not None and args.limit <= 0:
        parser.error("--limit must be positive")
    if args.verify_samples < 0:
        parser.error("--verify-samples must be nonnegative")
    if (args.model_name or args.revision) and len(set(args.encoder or ENCODER_SPECS)) != 1:
        parser.error("--model-name and --revision require exactly one --encoder")
    if args.legacy_cache_dir and not args.migrate_only:
        parser.error("--legacy-cache-dir requires --migrate-only")
    if args.check_crc and not args.check:
        parser.error("--check-crc requires --check")
    return args


def main():
    args = parse_args()
    with open(args.config, encoding="utf-8") as stream:
        config = YAML(typ="safe", pure=True).load(stream)
    encoders = tuple(dict.fromkeys(args.encoder or ENCODER_SPECS))
    splits = tuple(dict.fromkeys(args.split or SPLITS))
    if not (args.check or args.migrate_only) and config["audio_args"].get("random_crop", False):
        raise ValueError("Set audio_args.random_crop: false for reusable offline features.")
    store = OfflineFeatureStore(args.legacy_cache_dir or args.cache_dir)
    consolidated = ConsolidatedFeatureStore(args.cache_dir)
    runtimes = {}
    errors = 0
    for encoder_name in encoders:
        for split in splits:
            errors += run_job(config, encoder_name, split, args, store, consolidated, runtimes)
    if errors:
        action = "Cache check" if args.check else "Feature extraction"
        raise SystemExit(f"{action} finished with {errors} failure(s).")


if __name__ == "__main__":
    main()
