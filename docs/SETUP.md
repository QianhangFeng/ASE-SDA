# Reproducibility and platform setup

Start with the [README reconstruction workflow](../README.md). Run commands from the repository root unless noted otherwise.

## Python, GPU, and system prerequisites

- Install Git and [uv](https://docs.astral.sh/uv/getting-started/installation/) and use a writable checkout. The lock targets **CPython 3.12**, **PyTorch and TorchAudio 2.11.0+cu128**, and **TorchVision 0.26.0+cu128** on **Windows x86-64 (AMD64)** and **glibc Linux x86-64** (glibc 2.28 or newer). Alpine/musl, macOS, and ARM are not lock targets. Windows runtime evidence is from Windows 11; the Linux lock target is not a runtime certification. `uv sync --locked --python 3.12` installs the default `venv-snapshot` group too and fails rather than updating an inconsistent lock. Dependencies come from public PyPI and the explicit public CUDA 12.8 PyTorch wheel index.
- For GPU runs, use a CUDA-compatible NVIDIA GPU and a driver that supports CUDA 12.8. A practical baseline is the [CUDA 12.8 Update 1 driver](https://docs.nvidia.com/cuda/archive/12.8.1/cuda-toolkit-release-notes/index.html): **572.61+ on Windows / 570.124.06+ on Linux**. Check `nvidia-smi`; upgrade for newer GPU models when required. The tested Windows PyTorch build reports SM 75, 80, 86, 90, 100, and 120. No standalone CUDA toolkit or compiler is needed for the documented workflow; CUDA userspace dependencies come with the locked PyTorch distributions. CPU diagnostics can use `--device cpu` for feature extraction without an NVIDIA driver; this lock still installs the CUDA builds, not a separate CPU-only distribution.
- SoundFile's target wheels bundle libsndfile for Clotho WAV decoding. External FFmpeg shared libraries are optional for TorchCodec media decoding, not required for the Clotho WAV fallback.
- Windows dataset extraction uses inbox `tar.exe` (libarchive, with .7z support). On Linux setup uses `bsdtar` if present, otherwise it acquires official standalone 7-Zip 25.01 for x86-64 and verifies the GitHub release asset's SHA-256. GNU tar alone cannot read .7z. If the 7-Zip release is blocked, make `bsdtar` available (for example, install `libarchive-tools` on Debian/Ubuntu).
- The SLURM scripts in [hpc/](../hpc) are optional Linux cluster examples. Sync the repository environment before submission and ensure `uv`, the project, and resource directories are accessible on compute nodes. If your site requires an account or partition, pass it to `sbatch`.

Setup requires access to the upstream sources below and their download endpoints. Default setup does not require pre-populated package or model caches, a custom `PYTHONPATH`, or a separately installed Java. Leave external-resource and Java overrides unset for the managed defaults.

## Expected directory layout

Key paths after setup and full feature extraction, plus the experiment artifacts produced by a scored run. **[git]** = tracked; **[external]** = installed, downloaded, or unpacked by setup; **[local]** = generated. Braces abbreviate alternatives, not literal path names.

```text
ASE-SDA/
├── README.md, SETUP.md, pyproject.toml, uv.lock, lightningTrain.py   [git]
├── models/, data_handling/, tools/, tests/                          [git]
├── settings/                                                       [git]
│   ├── settings.yaml, blacklist.json
│   └── tokenizer.json, bart-base-config.json
├── .venv/                                                          [external]
│   └── Lib/site-packages/ (Windows) or lib/python3.12/site-packages/ (Linux)
├── data/clotho/
│   ├── clotho_captions_{development,validation,evaluation}.csv        [git]
│   ├── clotho_audio_{development,validation,evaluation}.7z           [external, retained on fresh setup]
│   └── {development,validation,evaluation}/*.wav                     [external, extracted]
├── pretrained_models/                                              [external]
│   ├── dasheng-base/
│   │   ├── config.json, preprocessor_config.json, model.safetensors
│   │   └── configuration_dasheng.py, feature_extraction_dasheng.py, modeling_dasheng.py
│   ├── hf_cache/models--laion--clap-htsat-unfused/snapshots/
│   │   └── 8fa0f1c6d0433df6e97c127f64b2a1d6c0dcda8a/
│   │       └── config.json, preprocessor_config.json, pytorch_model.bin
│   ├── BEATs_iter3_plus_AS2M.pt
│   └── unilm/beats/{BEATs.py,backbone.py,modules.py}
└── outputs/
    ├── clotho_tools/7zip-25.01/                                     [external, Linux fallback only]
    ├── evaluation_dependencies/                                    [external]
    │   ├── downloads/                                              # retained Temurin installer archive
    │   ├── temurin-11.0.29+7/bin/{java.exe,java}
    │   └── spice/{spice-1.0.jar,lib/*.jar}
    ├── audio_features/{dasheng,clap,beats}/                          [local]
    │   ├── {development,validation,evaluation}.pt                   # nine consolidated archives total
    │   └── <split>/<hash-prefix>/<path-hash>.pt                     # retained per-clip extraction stages
    └── experiments/<experiment-id>/                                [local, after training]
        ├── config.yaml, metadata.json
        ├── checkpoints/{last.ckpt,<scored-checkpoints>.ckpt,selection.json}
        ├── logging/<run-id>/{config.yaml,metadata.json,csv/metrics.csv}
        ├── validation/<training-run-id>/val_captions_epochNN.csv
        └── evaluation/<run-id>/{config.yaml,metadata.json,csv/metrics.csv,csv/eval_captions_epochNN.csv}
```

PTB tokenizer and METEOR's JAR and paraphrase table live in `pycocoevalcap` in the virtual environment. CPython itself and uv's download cache normally live outside the checkout. A standalone validation run has its own `validation/<run-id>/` with configuration, metadata, and a `csv/` directory. External resources and generated outputs in the tree are not tracked by Git.

## Resources and verification

| Resource | Origin and storage |
| --- | --- |
| Clotho captions, training YAML, text tokenizer, default BART config | Tracked in Git ([data/clotho/](../data/clotho), [settings/](../settings)). BART starts from scratch using the checked-in [facebook/bart-base configuration at aadd2ab0](https://huggingface.co/facebook/bart-base/tree/aadd2ab0ae0c8268c7c9693540e9904811f36177) and local tokenizer. Pretrained BART is an optional configuration; Transformers then loads model and tokenizer from the pinned default revision or the explicitly configured source. |
| Clotho v2.1 WAVs | The development, validation, and evaluation archives download from [Zenodo record 4783391](https://zenodo.org/records/4783391). Each extracts to `data/clotho/<split>/*.wav`. Clotho metadata CSVs and other release splits are not used by this project. |
| Dasheng, CLAP, BEATs | Dasheng and CLAP come from pinned Hugging Face revisions. BEATs weights come from Microsoft's published checkpoint; UniLM Python sources use upstream URLs on `master` but are pinned by size and SHA-256. [The encoder manifest](../models/pretrained_resources.py) gives exact URLs, paths, and checksums. If a publisher moves or changes a required file, obtain the exact matching bytes from a mirror or backup and run the resource check. See [ENCODER_MIGRATION.md](./ENCODER_MIGRATION.md) for encoder-specific details. |
| Caption scorer runtime | The lock installs `pycocoevalcap==1.2`. Setup adds Java and the missing SPICE assets under `outputs/evaluation_dependencies/`. See below. |
| Offline features, run logs and checkpoints | Generated under `outputs/`, ignored by Git. Default feature path: `outputs/audio_features/<encoder>/<split>.pt`. Back up experiment directories if you need to retain results or resume training. |

Use the combined setup and check in the README, or work on a single component:

```sh
uv run --locked -m tools.setup_clotho
uv run --locked -m tools.setup_audio_encoders --encoder dasheng
uv run --locked -m tools.setup_caption_evaluation
```

Each module accepts `--check`, which does not write or fetch its resources. As in the README, use `uv run --no-sync` for verification after syncing so uv does not update the environment. A nonzero status means at least one required resource failed verification. Feature verification is separate and is part of the README workflow.

### Clotho download and repair

Setup verifies the tracked caption CSVs and WAV contents for 3,839 development clips and 1,045 clips each in validation and evaluation. It checks archive size and published MD5 before extraction. A valid WAV split short-circuits setup and check mode, so a retained archive is not rehashed when the extracted split already passes. Interrupted transfers resume; a failed checksum after resuming triggers a retry from byte zero. If setup reports a modified caption CSV, restore the tracked version or keep the custom CSV in a separate training configuration; setup will not overwrite it.

`tools.setup_clotho` accepts `--split development` (repeatable) and `--data-dir /path/to/clotho`. For a new alternate root, the script copies the tracked captions. Set the three WAV directories and caption CSVs to match in a custom YAML passed to training/extraction with `--config`. Relative Clotho paths anchor at the repository root; absolute paths remain supported.

### Caption metrics

The pinned COCO wheel supplies BLEU-1 through BLEU-4, ROUGE-L, CIDEr, the PTB tokenizer (CoreNLP 3.4.1), METEOR 1.5 and its paraphrase table, and SPICE 1.0 and its companion JARs. Managed setup installs [Eclipse Temurin 11.0.29+7](https://github.com/adoptium/temurin11-binaries/releases/tag/jdk-11.0.29%2B7) from Adoptium's GitHub release and [Stanford CoreNLP 3.6.0 code and models](https://repo.maven.apache.org/maven2/edu/stanford/nlp/stanford-corenlp/3.6.0/) from Maven Central. Setup verifies the Temurin archive at acquisition. The resource check runs Java to verify its version and checks the assembled scorer files against the CoreNLP digests and the wheel manifest. Rerunning setup repairs missing or damaged external JARs. If the wheel itself is damaged, run `uv sync --locked --reinstall-package pycocoevalcap`.

**SPIDEr = (CIDEr + SPICE) / 2** for both aggregate and per-audio metrics. The adapter omits SPICE's optional native LMDB cache to avoid platform-dependent JNI code; the score calculation is unchanged. Leave memory for the Java subprocesses (METEOR has a 2 GiB heap limit and SPICE has an 8 GiB heap limit), training, and any preloaded features.

By default, check mode and scoring require the bundled Java build; they do not silently fall back to `PATH`. To use an existing Java 11 executable or cluster module, set `ASE_SDA_JAVA` to its executable and keep it set for setup, training, and scoring. Set it with `$env:ASE_SDA_JAVA = 'C:\path\to\java.exe'` in PowerShell or `export ASE_SDA_JAVA=/path/to/java` in a POSIX shell. `--system-java` opts into `PATH` for that setup or check invocation only; `SPICE_JAVA` is a legacy alias for the override. SPICE requires Java 8–14 with Nashorn; the check probes for the Nashorn module on Java 9–14. Java 15+ is not compatible with this SPICE release. Set `ASE_SDA_EVALUATION_HOME` before setup and scoring if the assembled resources live elsewhere.

Setup reuses accessible resources with matching checksums. It distinguishes denied access from missing or damaged files and does not replace or redownload inaccessible files. Some older Windows installations retained restricted ACLs from temporary staging directories. If this affects your checkout, first run the check as the asset-owning account or have the owner restore inherited read/traverse/execute access on the managed Temurin tree and read/traverse access on the SPICE tree for the evaluation account. Only rerun setup to repair files that still fail their checks after access is restored.

Run the metric regression after setup:

```sh
uv run --no-sync -m unittest discover -s tests -p test_caption_metrics.py -v
```

Normal validation and evaluation require scoring assets. `--skip-validation` and `--smoke` are diagnostic modes; neither selects a scored checkpoint.

#### Optional FENSE research extension

`new_eval_metrics.new_evaluate_metrics` is not used by managed training, validation, or evaluation. It uses the [FENSE upstream source at 9c76bca7](https://github.com/blmoistawinde/fense/tree/9c76bca78e14cdc33c7e6db758fa19bc0d073f09), with additional `sentence-transformers` and `matplotlib` dependencies. The upstream evaluator acquires its default `paraphrase-TinyBERT-L6-v2` SentenceTransformer and the model/tokenizer identified by its [V0.1 base fluency-checker checkpoint](https://github.com/blmoistawinde/fense/releases/tag/V0.1), whose published SHA-256 is `1a719f090af70614bbdb9f9437530b7e133c48cfa4a58d964de0d47fc974a2fa`. Unlike the COCO stack, the extension and its model downloads are **not** part of the verified, locked setup. To investigate it, install the pinned upstream source in a separate research environment (not the locked project environment) with the [upstream installation instructions](https://github.com/blmoistawinde/fense/tree/9c76bca78e14cdc33c7e6db758fa19bc0d073f09#installation). FENSE initialization and scoring have not been verified against this lock.

## Experiments and checkpoints

The entry point uses one Lightning device; it does not shard corpus scoring or manage experiments across distributed ranks. DataLoader workers are independent of device count. Offline `mmap` is the default. Preload mode may need substantial RAM and, on Linux, shared memory for spawned workers. If host memory is constrained, try `mmap` with `--num-workers 0`. If extraction runs out of GPU memory, invoke it separately for each encoder and consider a smaller `--batch-size`: the all-encoder invocation retains already initialized backbones as it proceeds.

If you are reusing an older checkout and its cache fails verification, use the [audited migration](./ENCODER_MIGRATION.md#audited-pre-pinning-clotho-archives) only when its historical provenance matches. Otherwise, rebuild the affected splits into a new `--cache-dir` rather than relabeling their features. Use the same cache root for verification and for `--offline-cache-root` when training.

Replace the placeholders below with the printed experiment ID and, where used, the filename from `checkpoints/selection.json`. The [README](../README.md#4-train-and-evaluate) gives the standalone held-out evaluation command.

```sh
uv run --no-sync lightningTrain.py --checkpoint "outputs/experiments/EXPERIMENT_ID/checkpoints/last.ckpt" --epochs 120
uv run --no-sync lightningTrain.py --init-weights "outputs/experiments/EXPERIMENT_ID/checkpoints/SELECTED.ckpt" --encoder dasheng --feature-mode offline
uv run --no-sync lightningTrain.py --mode validate --checkpoint "outputs/experiments/EXPERIMENT_ID/checkpoints/SELECTED.ckpt"
```

For a fresh run, use the [default settings](../settings/settings.yaml) or pass a custom YAML with `--config`. The experiment saves the resolved `config.yaml` and records the effective AdamW and scheduler settings in `metadata.json`. Each training invocation also saves its own configuration and metadata. Its `csv/metrics.csv` logs the actual per-group learning rates during training, including warmup and decay. See the [training configuration guide](../README.md#configure-training) for available strategies and gradient clipping.

Resuming with `--checkpoint` keeps the same experiment and restores optimizer, scheduler, and training progress from the checkpoint. The saved run configuration governs optimization, gradient accumulation, and gradient clipping; use `--init-weights` instead to apply new settings in a new experiment with compatible non-encoder tensors. `--epochs` changes the total training budget, not the scheduler horizon restored from the checkpoint. If training continues beyond the original cosine annealing horizon, the learning rate stays at its configured floor.

For a new run, older AdamW YAML files still work: the former flat scheduler settings are converted to the nested format, and a positive `training.clip_grad` becomes `gradient_clip_norm`. On resume from a managed checkpoint whose saved config uses `training.clip_grad`, clipping remains disabled because the old training loop did not apply it. Checkpoints from an optimizer other than AdamW cannot be fully resumed; use `--init-weights` with an AdamW configuration.

Standalone validation scores a checkpoint on validation; it does not promote it to best. Held-out evaluation requires the validation-selected checkpoint and its saved beam. Managed resume and evaluation need the source run's configuration and experiment metadata as well as the checkpoint. Keep the entire experiment directory; saved configurations can contain absolute dataset and cache paths. Older checkpoints without managed provenance can be used for warm starts or, with their original `--config`, for standalone validation.

## Storage and hardware measurements

The table sums logical file lengths on an existing Windows checkout (GiB = 2³⁰ bytes). It does not measure actual blocks allocated, which can differ because of allocation overhead or hard links. It excludes historical experiments, benchmarks, and unrelated caches.

| Component | Measured GiB | Scope |
| --- | ---: | --- |
| Python virtual environment | 4.81 | Windows `.venv`; includes the COCO scorer wheel (0.10 GiB) |
| Clotho archives | 6.57 | All three retained `.7z` files |
| Clotho extracted WAVs | 10.96 | Development 7.09; validation 1.94; evaluation 1.92 |
| Dasheng | 0.32 | Managed weights, configs, and Python sources |
| CLAP | 0.57 | Managed weights and configs |
| BEATs | 0.34 | Managed weights and Python sources |
| External SPICE/CoreNLP assets | 0.39 | Outside `.venv`; bundled Java and its download archive are not included |
| Bundled Java and installer | Not measured | Local runtime directory was unreadable in this inspection; no installer archive was available to measure |
| **Measured resources subtotal** | **23.95** | Includes tracked captions; excludes Java, separately managed Python (0.06 GiB on this host), and uv's download cache |

The table measures the **historical** consolidated files. The original archives fail the current default identity check. A provenance-verified migration preserved their feature bytes and published compatible copies under `outputs/audio_features_pinned`; keeping both roots costs about 31.08 GiB more than the historical footprint below.

| Historical consolidated cache | Development (GiB) | Validation (GiB) | Evaluation (GiB) | Total (GiB) |
| --- | ---: | ---: | ---: | ---: |
| Dasheng | 6.18 | 1.69 | 1.68 | 9.55 |
| CLAP | 1.63 | 0.45 | 0.44 | 2.52 |
| BEATs | 12.31 | 3.37 | 3.34 | 19.02 |
| **All nine archives** | | | | **31.08** |

The historical per-clip stages add **31.10 GiB**. The measured subtotal is **55.04 GiB** with the historical consolidated files and **86.13 GiB** with their stages. Those totals are planning proxies for current defaults, not measurements of a fresh installation; they exclude Java, uv's cache, and other overhead. **Start with roughly 110 GiB free for reconstruction**, plus room for new experiment outputs and any additional package-cache or platform-specific overhead. This is a planning estimate, not a minimum.

- **Downloads and Clotho extraction:** Archives and WAVs coexist; the fresh-setup estimate includes both. Download fragments become the final archives. Repairing an existing split can temporarily require room for an additional extracted split (about 7.09 GiB for development).
- **Feature extraction:** Per-clip stages are retained. Publishing a split temporarily needs a raw tensor and a new packed archive at the same time. The new archive becomes the final file; using the largest historical split as a guide, allow about 12 GiB above the final footprint for the scratch tensor. Replacing an existing archive can also briefly keep the old archive alongside the new one.
- **RAM and VRAM:** Minimums and peaks for full reconstruction, all-encoder extraction, and full-corpus scored training have not been measured. The [Windows CLAP benchmark](./OFFLINE_FEATURE_BENCHMARK.md) used a 16 GiB RTX 5080 Laptop GPU, batch size 8, FP32 training updates, and zero workers for the reported comparison. It measured 1,401 MiB peak PyTorch GPU allocations and 2,314 MiB peak main-process working set for mmap (3,737 MiB for preload). Those figures exclude validation and checkpointing, are not total GPU/system use, and do not generalize to other encoders. The Java heap limits above are not measured RAM requirements.

## What can be reconstructed

- **Environment:** The checked-in lock can recreate the supported Python dependency sets, given the relevant wheels and source distributions. The host OS, driver, hardware, and CPython patch release are separate from the lock.
- **Resources:** Managed setup retrieves and verifies the required Clotho WAVs, pretrained audio encoders, and caption evaluation assets. Default offline feature caches are regenerated from those inputs, not downloaded. The workflow depends on publishers continuing to serve the pinned bytes; back up those assets if you need to rebuild without Internet access.
- **Experiments:** The code and configuration allow a new run, but reconstruction does not recover historical logs, checkpoints, or evaluation results. Restore those from a separate backup or distribution if one exists. A lock, verified resources, and a fixed seed do not guarantee numerically identical features, checkpoints, or scores across devices, runtimes, or repeated training runs.

The historical `label_tagging.py` and exploratory `test.py`, `tools/dataset.py`, `tools/config_loader.py`, and `tools/loss.py` are outside the managed Clotho workflow. They refer to earlier model code or optional inputs and dependencies not distributed with this repository. AudioCaps, WavCaps, and the FENSE extension are not required.

## Verification status

The checks below use an existing Windows checkout and local assets unless stated otherwise. The lock checks used uv 0.13.14; the installed interpreter was CPython 3.12.16. A dry-run checks a dependency plan, not wheel installation, importability, CUDA, Java, or training on the target OS.

| Check | Result and scope |
| --- | --- |
| Windows dependency resolution | **Passed (dry-run):** `uv sync --locked --dry-run --python-platform x86_64-pc-windows-msvc` planned no changes to the existing Windows environment. |
| Linux dependency resolution | **Passed (dry-run from Windows):** `uv sync --locked --dry-run --python-platform x86_64-manylinux_2_28` produced a Linux install plan. No Linux wheels were installed in this check. |
| Lockfile consistency | **Passed:** `uv lock --check`; no lock change. |
| Installed dependency consistency | **Passed on Windows:** `uv pip check`; the installed dependency graph is consistent. |
| Dataset integrity | **Passed on local Windows assets:** prior managed setup checks verified all three caption CSVs and WAV splits; all three retained archive MD5s were independently rechecked during this review. |
| Pretrained encoder resources | **Passed on local assets:** all 13 files required by the managed Dasheng, CLAP, and BEATs manifest matched their pinned SHA-256 values. |
| Encoder initialization without a user-wide Hugging Face cache | **Passed on Windows with the managed files already present:** all three encoders initialized without a preexisting user-wide Hub cache. This does not verify fresh model acquisition. |
| Caption metrics and Java | **Blocked in the inspection account:** the pinned COCO wheel's required assets pass their checksums, but Windows denies access to the managed Temurin executable and all 20 assembled SPICE/CoreNLP JARs. The updated verifier reports the denied paths and does not redownload them. The current real-scoring test skipped; saved Windows scored-run logs are evidence for the earlier environment only. |
| Offline feature extraction and cache verification | **Partially verified:** the current one-clip Dasheng validation cache passed FP32, coverage, identity, and CRC checks. Earlier real-pretrained checks exercised all three encoders; the [CLAP benchmark](./OFFLINE_FEATURE_BENCHMARK.md) also compared legacy records against their consolidated equivalents on all three splits under historical settings. |
| Unit and regression tests | **Earlier Windows run:** 64 passed, one skipped (real COCO scoring, blocked by access). A separate saved run passed its real COCO scoring test. |
| Clean-machine installation | **Not performed** on either platform. |
| Fresh downloads of all external resources | **Not verified as a complete run**; checks against existing files are not download tests. |
| Native Linux runtime | **Not verified**; no native Linux run is recorded. |
| Complete offline cache migration | **Passed on Windows:** all nine migrated FP32 archives passed the unmodified checker with exact dataset coverage and full ZIP CRC. Migration checked the entire feature tensor byte-for-byte against its historical source. No full-corpus re-extraction was needed. |
| End-to-end training and evaluation | **Partially verified on Windows:** prior real GPU smokes ran for all three encoders without scored evaluation. A separate real Dasheng offline run used six clips per split, batch size 2, zero workers, and one training batch per epoch for two epochs. It selected epoch 0 by validation SPIDEr and scored held-out captions both automatically and in standalone evaluation. No full-corpus scored run is documented for the current managed workflow. |

The [training pipeline audit](./TRAINING_PIPELINE_AUDIT.md) describes the earlier Windows smoke and equivalence checks. After setup, run the current unit/regression suite with `uv run --no-sync -m unittest discover -s tests -v`. Inspect whether the real caption scoring test ran or skipped; a skipped test is not a Java/scorer pass.

To verify clean reconstruction, run the README from a new checkout on **each** target OS with no pre-populated package, Hub, or project caches and no Java overrides. Record locked installation and dependency checks, fresh downloads and integrity checks, native encoder initialization and caption scoring, and the current unit suite. Then build and CRC-check all nine full archives, run scored training and held-out evaluation, and record disk peaks and resource use. Keep the commit, platform, interpreter, driver, hardware, run configuration, and experiment artifacts with the results.
