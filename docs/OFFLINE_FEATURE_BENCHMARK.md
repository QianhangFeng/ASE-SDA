# Offline feature benchmark

The comparison used all 3,839 real Clotho development clips (19,195 caption
examples) from a local CLAP FP32 feature cache. The legacy records occupied
1,754,659,771 bytes; their consolidated split occupied 1,750,054,853 bytes.
The host ran Windows 11 build 26300 with a Core Ultra 9 275HX (24 logical
CPUs), an RTX 5080 Laptop GPU (16 GiB), and PyTorch 2.11.0+cu128.

Each mode used a fresh Python process, the same seed-42 shuffled caption
order, batch size eight, one main-process PyTorch CPU thread, and two passes
through the same sample subset. The per-file baseline reproduced the old
validated deserialization path and padding; the other modes used the
production consolidated dataset and collator. The first collated batch had
the same SHA-256 digest across modes (features, attention mask, clip names,
and captions). A separate exhaustive CLAP sweep checked 3,839 development,
1,045 validation, and 1,045 evaluation clips: audio-ID lookups, original tensor
values and precision, sequence lengths, masks, and unchanged encoder/source
metadata matched the legacy records in both load modes.

## DataLoader only

Each pass consumed 600 batches (4,800 caption examples), without updating a
model. The first/repeat rates below exclude iterator creation; with zero
workers iterator creation took less than a millisecond.

| Workers | Storage | Dataset init s | First / repeat examples/s | Repeat `next()` wait ms | Main-process peak MiB |
| ---: | --- | ---: | ---: | ---: | ---: |
| 0 | Individual files | 0.112 | 823 / 843 | 9.488 | 782 |
| 0 | Consolidated mmap | 0.437 | 5,405 / 12,691 | 0.626 | 2,067 |
| 0 | Consolidated preload | 1.068 | 10,820 / 11,068 | 0.718 | 2,464 |
| 2 persistent | Individual files | 0.109 | 1,446 / 1,489 | 5.365 | 759 |
| 2 persistent | Consolidated mmap | 0.438 | 3,776 / 6,541 | 1.214 | 783 |
| 2 persistent | Consolidated preload | 1.774 | 5,657 / 6,742 | 1.179 | 4,119 |

With zero workers, repeated-pass throughput was **15.1×** legacy for mmap
and **13.1×** for preload in the second set of runs. An earlier set measured
829/11,126/12,933 examples/s for legacy/mmap/preload respectively: the
improvement over legacy was consistent; the ranking of mmap and preload was
not. Preloading took longer to initialize and had a greater process peak.
With two workers, consolidated rates were **4.4×** and **4.5×** legacy, but
were lower than the zero-worker consolidated rates. Prefetch queues and
cross-process batch copies added overhead even though each worker mapped the
same archive or shared the same preloaded storage.

The zero-worker repeat windows recorded host CPU utilization of 18.6%,
20.6%, and 37.5% for legacy, mmap, and preload, respectively. System-wide
physical read/write rates were 0.001/0.282, 0.134/0.000, and 48.806/0.063
MiB/s. The preload window partially overlapped a separate CLAP validation
cache migration; the physical read number cannot be attributed to the loader.
The low legacy CPU average and almost no physical reads coexist with high
batch wait: opening, deserializing, validating, and allocating tensors remain
costly even when the filesystem cache supplies the bytes. In a separate
instrumented warm pass over 1,600 caption examples, legacy made 1,600
`torch.load` calls (0.882 s inside the calls out of 2.309 s overall). Both
consolidated modes loaded the archive once at construction and made **zero**
`torch.load` calls during iteration. That probe does not attribute the
remaining legacy time to individual operations.

Windows worker startup was substantial. For mmap with two workers and
prefetch depth two, a separate run measured 11.70 s of initial iterator
setup, versus under 1 ms on the repeated pass with persistent workers.
Disabling persistence required 10.67 s of second-pass iterator setup and
yielded 404 examples/s including setup, compared with 6,648/s when workers
were retained. Increasing prefetch depth to four with persistent workers
produced 6,270/s including second-pass setup: a deeper queue did not improve
this trial. For this workload, zero workers and mmap are a good starting
point; the recommendation may change with a different encoder or platform.

## Training

The training probe performed real CUDA forward, backward, gradient clipping,
and AdamW updates using the project's offline Q-Former/BART model and caption
loss in FP32. Four unmeasured warmup updates preceded the two measured passes
of 45 batches. It excludes model construction, validation, Lightning logging,
and checkpointing; it does include data loading and host-to-device copies.
The table reports the repeated second pass with no workers or pinned memory.

| Storage | Caption examples/s | Iteration ms | `next()` wait ms | CUDA inter-update gap ms | GPU busy % | Host CPU % | Main-process peak MiB | Peak PyTorch CUDA MiB | Physical read / write MiB/s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Individual files | 205.39 | 38.95 | 9.79 | 3.201 | 57.9 | 21.6 | 2,066 | 1,401 | 0.053 / 0.089 |
| Consolidated mmap | 224.40 | 35.65 | 1.01 | <0.001 | 67.5 | 21.3 | 2,314 | 1,401 | 0.078 / 0.185 |
| Consolidated preload | 213.19 | 37.52 | 1.10 | <0.001 | 62.3 | 30.7 | 3,737 | 1,401 | 0.000 / 0.539 |

Measured training throughput rose **9.3% with mmap** and **3.8% with
preload**. The much larger loader-only speedup did not translate directly to
training because GPU updates account for most of the step. `next()` wall time
can overlap previously queued GPU work; gaps were measured separately with
CUDA events on the update stream. All three modes had the same first and last
measured loss, respectively `8.52935791015625` and `7.639922142028809`.

With mmap, pinning and blocking transfers produced 214.0 examples/s; pinning
and non-blocking transfers produced 219.3/s. The unpinned blocking reference
was 224.4/s. These short single runs show no benefit over unpinned transfers
on this machine; they do not rule out benefits at different batch sizes,
worker counts, or copy/compute overlap.

## Reproduce

Keep the original CLAP per-audio records and migrate them to the consolidated
development split first. From the repository root in the documented project
environment, run once per storage mode, replacing `legacy` with `mmap` and
`preload` (a fresh process on each run):

```text
python -m tools.benchmark_audio_features --encoder clap --mode legacy --legacy-checkpoint-stats --batches 600 --passes 2
python -m tools.benchmark_audio_features --encoder clap --mode legacy --legacy-checkpoint-stats --phase train --batches 45 --passes 2
```

`--legacy-checkpoint-stats` accepts legacy records whose historical identity
matches the settings; it is unnecessary for records saved under the stable
identity. Use `--config` for non-default extraction settings, `--legacy-root`
and `--consolidated-root` if the formats are in different directories, and
`--json` to retain machine-readable trial data. To repeat worker trials use
`--num-workers 2` with or without `--persistent-workers` and vary
`--prefetch-factor`; for the CUDA transfer trials add `--pin-memory` and
optionally `--non-blocking`.

Physical disk throughput and CPU%, collected from Windows performance
counters, are system-wide; they include other processes, not just Python.
Main-process peak working set includes mapped pages resident in this process
and excludes independent worker working sets; it is not unique physical
memory across processes. `nvidia-smi` reports device-wide utilization for
GPU 0; the reported allocated-memory peak is PyTorch-only. The CUDA tests
used one fixed subset on one device, not a full training epoch. No system
cache reset was performed: first-pass figures are first touches in a new
process, **not guaranteed cold-disk measurements**. The near-zero physical
read rate in the repeated training trials is consistent with warm filesystem
caches; it does not imply that individual-file opens and deserialization were
cheap.
