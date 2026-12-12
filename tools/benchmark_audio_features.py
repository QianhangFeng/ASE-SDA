"""Compare legacy and consolidated Clotho caches, one fresh process per mode.

Run ``python -m tools.benchmark_audio_features --help`` for the reproducible
loader and real caption-model training probes. Telemetry is best effort:
Windows host counters and NVIDIA GPU utilization are system-wide samples.
"""

import argparse
import csv
import hashlib
import json
import os
import platform
import shutil
import statistics
import subprocess
import threading
import time
from pathlib import Path

import torch
from ruamel.yaml import YAML
from torch.utils.data import DataLoader, Dataset

from data_handling.audio_preprocessing import OfflineAudioCollator
from data_handling.captionmodule import CachedCaptionDataset, Total_dataset
from data_handling.text_transform import text_preprocess
from models.encoder_specs import ENCODER_SPECS, resolve_audio_args
from models.feature_cache import OfflineFeatureStore
from tools.training_config import resolve_fit_options, resolve_optimizer


class LegacyCaptionDataset(Dataset):
    """Pre-consolidation training path: validate and deserialize on every access."""

    def __init__(self, source, config, store, identity, legacy_identity):
        self.source = source
        self.store = store
        self.identity = identity
        self.legacy_identity = legacy_identity
        self.encoder = config["audio_encoder_args"]["model_arch"]
        self.feature_dim = None
        sample = self._load(0)
        self.feature_dim = sample["features"].shape[1]
        frequency = sample["metadata"]["windows"][0]["frequency_patches"] if self.encoder == "clap" else 1
        config["audio_encoder_args"].update(
            offline_feature_dim=self.feature_dim, offline_frequency_patches=frequency,
        )

    def __len__(self):
        return len(self.source.wav_paths)

    def _load(self, index):
        return self.store.require(
            self.encoder, self.source.cache_splits[index], self.source.wav_paths[index], self.identity,
            self.feature_dim, legacy_identity=self.legacy_identity,
        )

    def __getitem__(self, index):
        record = self._load(index)
        caption = text_preprocess(self.source.captions[index])
        return record, caption, Path(self.source.wav_paths[index]).name, record["features"].shape[0]


def legacy_collate(batch):
    """Original collation: derive validity from raw lengths after padding."""
    features, captions, names = [], [], []
    for record, caption, name, _ in batch:
        features.append(record["features"].to(torch.float32))
        captions.append(caption)
        names.append(name)
    lengths = torch.tensor([feature.shape[0] for feature in features])
    raw = torch.nn.utils.rnn.pad_sequence(features, batch_first=True)
    mask = torch.arange(raw.shape[1])[None, :] < lengths[:, None]
    return {"raw_features": raw, "attention_mask": mask}, captions, names


class SystemCounters:
    def __init__(self):
        self.gpu_process = None
        self.host = WindowsHostCounters() if os.name == "nt" else None
        self.gpu = []

    def _collect_gpu(self):
        for row in csv.reader(self.gpu_process.stdout):
            try:
                value = float(row[0])
            except (IndexError, ValueError):
                continue
            self.gpu.append((time.perf_counter(), value))

    def __enter__(self):
        if torch.cuda.is_available() and shutil.which("nvidia-smi"):
            command = [
                "nvidia-smi", "--id=0", "--query-gpu=utilization.gpu",
                "--format=csv,noheader,nounits", "--loop-ms=200",
            ]
            self.gpu_process = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True)
            threading.Thread(target=self._collect_gpu, daemon=True).start()
        return self

    def __exit__(self, *exc):
        if self.gpu_process is not None:
            self.gpu_process.terminate()
            self.gpu_process.wait()
        if self.host is not None:
            self.host.close()

    def start_window(self):
        if self.host is not None:
            self.host.sample()
        return time.perf_counter()

    def summarize(self, start, stop):
        result = self.host.values() if self.host is not None else {}
        gpu = [value for stamp, value in self.gpu if start <= stamp <= stop]
        result["gpu_counter_samples"] = len(gpu)
        if gpu:
            result["gpu_utilization_percent"] = statistics.mean(gpu)
        return result


class WindowsHostCounters:
    """Use two PDH samples per window, even for sub-second loader runs."""

    def __init__(self):
        import ctypes
        from ctypes import wintypes

        class Value(ctypes.Structure):
            _fields_ = [("status", wintypes.DWORD), ("value", ctypes.c_double)]

        self.pdh = ctypes.windll.pdh
        self.query = wintypes.HANDLE()
        self.counters = {}
        self.value_type = Value
        self.pdh.PdhOpenQueryW.argtypes = (wintypes.LPCWSTR, ctypes.c_size_t, ctypes.POINTER(wintypes.HANDLE))
        self.pdh.PdhAddEnglishCounterW.argtypes = (
            wintypes.HANDLE, wintypes.LPCWSTR, ctypes.c_size_t, ctypes.POINTER(wintypes.HANDLE),
        )
        self.pdh.PdhCollectQueryData.argtypes = (wintypes.HANDLE,)
        self.pdh.PdhGetFormattedCounterValue.argtypes = (
            wintypes.HANDLE, wintypes.DWORD, ctypes.POINTER(wintypes.DWORD), ctypes.POINTER(Value),
        )
        self.pdh.PdhCloseQuery.argtypes = (wintypes.HANDLE,)
        if self.pdh.PdhOpenQueryW(None, 0, ctypes.byref(self.query)) != 0:
            return
        paths = {
            "host_cpu_percent": r"\Processor(_Total)\% Processor Time",
            "host_available_mib_at_end": r"\Memory\Available Bytes",
            "physical_disk_read_mib_s": r"\PhysicalDisk(_Total)\Disk Read Bytes/sec",
            "physical_disk_write_mib_s": r"\PhysicalDisk(_Total)\Disk Write Bytes/sec",
        }
        for key, path in paths.items():
            handle = wintypes.HANDLE()
            if self.pdh.PdhAddEnglishCounterW(self.query, path, 0, ctypes.byref(handle)) == 0:
                self.counters[key] = handle

    def sample(self):
        if self.query:
            self.pdh.PdhCollectQueryData(self.query)

    def values(self):
        import ctypes

        self.sample()
        result = {}
        for key, handle in self.counters.items():
            value = self.value_type()
            if self.pdh.PdhGetFormattedCounterValue(handle, 0x00000200, None, ctypes.byref(value)) == 0:
                scale = 1 if key == "host_cpu_percent" else 2**20
                result[key] = value.value / scale
        return result

    def close(self):
        if self.query:
            self.pdh.PdhCloseQuery(self.query)


def peak_process_working_set_mib():
    if os.name == "nt":
        import ctypes
        from ctypes import wintypes

        class ProcessMemoryCounters(ctypes.Structure):
            _fields_ = [("cb", wintypes.DWORD), ("PageFaultCount", wintypes.DWORD)] + [
                (name, ctypes.c_size_t) for name in (
                    "PeakWorkingSetSize", "WorkingSetSize", "QuotaPeakPagedPoolUsage", "QuotaPagedPoolUsage",
                    "QuotaPeakNonPagedPoolUsage", "QuotaNonPagedPoolUsage", "PagefileUsage", "PeakPagefileUsage",
                )
            ]

        current_process = ctypes.windll.kernel32.GetCurrentProcess
        current_process.restype = wintypes.HANDLE
        get_memory_info = ctypes.windll.psapi.GetProcessMemoryInfo
        get_memory_info.argtypes = (wintypes.HANDLE, ctypes.POINTER(ProcessMemoryCounters), wintypes.DWORD)
        counters = ProcessMemoryCounters(cb=ctypes.sizeof(ProcessMemoryCounters))
        if get_memory_info(current_process(), ctypes.byref(counters), counters.cb):
            return counters.PeakWorkingSetSize / 2**20
    elif platform.system() == "Linux":
        import resource
        return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**10
    return None


def make_loader(args, config):
    source = Total_dataset(config, config["data_args"].get("fn_train", True))
    identity = OfflineFeatureStore.identity_from_config(config)
    if args.mode == "legacy":
        store = OfflineFeatureStore(args.legacy_root)
        legacy_identity = (
            OfflineFeatureStore.identity_from_config(config, legacy_checkpoint_stats=True)
            if args.legacy_checkpoint_stats else None
        )
        dataset = LegacyCaptionDataset(source, config, store, identity, legacy_identity)
        collator = legacy_collate
    else:
        from models.consolidated_features import ConsolidatedFeatureStore

        store = ConsolidatedFeatureStore(args.consolidated_root)
        dataset = CachedCaptionDataset(source, config, store, identity, source.cache_splits)
        collator = OfflineAudioCollator(config)
    required = args.batch_size * args.batches
    if required > len(dataset):
        raise ValueError(f"Requested {required} caption examples, but dataset contains {len(dataset)}.")
    sampler = torch.randperm(len(dataset), generator=torch.Generator().manual_seed(args.seed))[:required].tolist()
    return DataLoader(
        dataset, batch_size=args.batch_size, sampler=sampler, collate_fn=collator,
        num_workers=args.num_workers, pin_memory=args.pin_memory, persistent_workers=args.persistent_workers,
        prefetch_factor=args.prefetch_factor if args.num_workers else None,
    )


def make_training_step(args, config):
    from models.new_bart_token_enc import BartCaptionModel

    torch.manual_seed(args.seed)
    model = BartCaptionModel(config).to(args.device).train()
    optimizer = model.configure_optimizers()["optimizer"]
    clip_norm = config["training"]["gradient_clip_norm"]

    def update(batch):
        audio, captions, names = batch
        audio = {key: value.to(args.device, non_blocking=args.non_blocking) for key, value in audio.items()}
        optimizer.zero_grad(set_to_none=True)
        loss = model.training_step((audio, captions, names), 0)
        loss.backward()
        if clip_norm is not None:
            torch.nn.utils.clip_grad_norm_(model.parameters(), clip_norm)
        optimizer.step()
        return loss.detach()

    return update


def batch_fingerprint(batch):
    audio, captions, names = batch
    fingerprint = hashlib.sha256(json.dumps([captions, names]).encode("utf-8"))
    for key in sorted(audio):
        fingerprint.update(audio[key].contiguous().numpy().tobytes())
    return fingerprint.hexdigest()


def _measure_pass(args, loader, update, pass_number, counters):
    cuda = torch.device(args.device).type == "cuda" and update is not None
    if cuda:
        torch.cuda.reset_peak_memory_stats(args.device)
    start = counters.start_window()
    iterator = iter(loader)
    iterator_ready = time.perf_counter()
    waits, losses, cuda_events = [], [], []
    for index in range(len(loader)):
        before_batch = time.perf_counter()
        batch = next(iterator)
        waits.append(time.perf_counter() - before_batch)
        if index == 0:
            fingerprint = batch_fingerprint(batch)
        if update is not None:
            if cuda:
                before_update = torch.cuda.Event(enable_timing=True)
                before_update.record()
            losses.append(update(batch))
            if cuda:
                after_update = torch.cuda.Event(enable_timing=True)
                after_update.record()
                cuda_events.append((before_update, after_update))
    if cuda:
        torch.cuda.synchronize(args.device)
    end = time.perf_counter()
    measured = end - iterator_ready
    result = {
        "pass": pass_number, "batches": len(waits), "caption_samples": args.batch_size * len(waits),
        "iterator_setup_s": iterator_ready - start, "iteration_window_s": measured,
        "first_batch_wait_ms": waits[0] * 1000,
        "average_batch_wait_ms": statistics.mean(waits) * 1000,
        "samples_s": args.batch_size * len(waits) / measured,
        "iteration_ms": 1000 * measured / len(waits),
        "samples_s_including_iterator_setup": args.batch_size * len(waits) / (end - start),
        "first_batch_sha256": fingerprint, "peak_main_process_working_set_mib": peak_process_working_set_mib(),
        **counters.summarize(start, end),
    }
    if losses:
        result["first_loss"], result["last_loss"] = losses[0].item(), losses[-1].item()
    if cuda:
        result["peak_torch_gpu_allocated_mib"] = torch.cuda.max_memory_allocated(args.device) / 2**20
        result["average_cuda_update_ms"] = statistics.mean(start.elapsed_time(end) for start, end in cuda_events)
        if len(cuda_events) > 1:
            result["average_cuda_inter_update_gap_ms"] = statistics.mean(
                previous_end.elapsed_time(next_start)
                for (_, previous_end), (next_start, _) in zip(cuda_events, cuda_events[1:])
            )
    del iterator
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("legacy", "mmap", "preload"), required=True)
    parser.add_argument("--phase", choices=("loader", "train"), default="loader")
    parser.add_argument("--config", default="settings/settings.yaml")
    parser.add_argument("--encoder", choices=ENCODER_SPECS, default="clap")
    parser.add_argument("--legacy-root", default="outputs/audio_features")
    parser.add_argument("--consolidated-root", default="outputs/audio_features")
    parser.add_argument("--legacy-checkpoint-stats", action="store_true", help="Accept older per-audio records with a matching historical cache identity.")
    parser.add_argument("--decoder-model", help="Optional local BART model configuration directory.")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--batches", type=int, default=200)
    parser.add_argument("--passes", type=int, default=2)
    parser.add_argument("--warmup-batches", type=int, default=4, help="Unmeasured optimizer updates before training measurements.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--cpu-threads", type=int, default=1)
    parser.add_argument("--prefetch-factor", type=int, default=2)
    parser.add_argument("--persistent-workers", action="store_true")
    parser.add_argument("--pin-memory", action="store_true")
    parser.add_argument("--non-blocking", action="store_true")
    parser.add_argument("--json", type=Path, help="Save a machine-readable report at this path.")
    args = parser.parse_args()
    if min(args.batch_size, args.batches, args.passes, args.cpu_threads, args.prefetch_factor) <= 0:
        parser.error("batch size, batches, passes, CPU threads, and prefetch factor must be positive")
    if args.num_workers < 0 or (args.persistent_workers and not args.num_workers):
        parser.error("persistent workers require a positive worker count")
    if args.warmup_batches < 0:
        parser.error("warmup batch count cannot be negative")
    with open(args.config, encoding="utf-8") as stream:
        config = YAML(typ="safe", pure=True).load(stream)
    cfg = config["audio_encoder_args"]
    if cfg["model_arch"] != args.encoder:
        cfg["model_name"] = None
    cfg.update(model_arch=args.encoder, feature_mode="offline", offline_loading=args.mode)
    config["data_args"].update(batch_size=args.batch_size, num_workers=args.num_workers)
    config["audio_args"] = resolve_audio_args(config)
    if args.decoder_model:
        config["text_decoder_args"]["name"] = args.decoder_model
    if args.phase == "train":
        config["optim_args"] = resolve_optimizer(config["optim_args"])
        resolve_fit_options(config["training"])
        if (config["optim_args"]["scheduler"]["interval"] != "epoch"
                or config["training"]["accumulate_grad_batches"] != 1):
            parser.error("the training probe requires an epoch scheduler and no gradient accumulation")

    torch.set_num_threads(args.cpu_threads)
    if args.phase == "train" and torch.device(args.device).type == "cuda":
        torch.cuda.set_device(args.device)
    results = []
    with SystemCounters() as counters:
        start = counters.start_window()
        loader = make_loader(args, config)
        end = time.perf_counter()
        startup = {"dataset_init_s": end - start, **counters.summarize(start, end)}
        update = make_training_step(args, config) if args.phase == "train" else None
        if update is not None and args.warmup_batches:
            warm_indices = loader.sampler[:args.batch_size]
            warm_batch = loader.collate_fn([loader.dataset[index] for index in warm_indices])
            for _ in range(args.warmup_batches):
                update(warm_batch)
            if torch.device(args.device).type == "cuda":
                torch.cuda.synchronize(args.device)
            del warm_batch
        for pass_number in range(1, args.passes + 1):
            result = _measure_pass(args, loader, update, pass_number, counters)
            results.append(result)
            print(f"pass {pass_number}: {result['samples_s']:.1f} caption samples/s", flush=True)

    report = {
        "options": vars(args), "platform": platform.platform(), "logical_cpus": os.cpu_count(),
        "pytorch": torch.__version__, "dataset_caption_samples": len(loader.dataset),
        "gpu": torch.cuda.get_device_name(args.device) if torch.device(args.device).type == "cuda" and torch.cuda.is_available() else None,
        "startup": startup, "results": results,
    }
    payload = json.dumps(report, indent=2, default=str)
    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(payload + "\n", encoding="utf-8")
    print(payload)


if __name__ == "__main__":
    main()
