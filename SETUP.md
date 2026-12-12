# Reproducibility and platform setup

Run these commands from the repository root. See the [README](./README.md) for the short setup and training commands.

## Python, GPU, and system prerequisites

- Install [uv](https://docs.astral.sh/uv/getting-started/installation/). Run `uv python install 3.12` and `uv sync --locked`. The same lock resolves **CPython 3.12**, **PyTorch and TorchAudio 2.11.0+cu128**, and **TorchVision 0.26.0+cu128** on Windows AMD64 and on glibc Linux x86-64. Linux needs **glibc 2.28 or newer**; Alpine/musl, macOS, and ARM are not lock targets. Dependencies come from public PyPI and, for the three PyTorch packages, the explicit public CUDA 12.8 wheel index.
- For GPU runs, use a CUDA-compatible NVIDIA GPU and a driver that supports CUDA 12.8. A practical baseline is the [CUDA 12.8 Update 1 driver](https://docs.nvidia.com/cuda/archive/12.8.1/cuda-toolkit-release-notes/index.html): **572.61+ on Windows / 570.124.06+ on Linux**. Check `nvidia-smi`; upgrade for newer GPU models when required. The tested Windows PyTorch build reports SM 75, 80, 86, 90, 100, and 120. No standalone CUDA toolkit or compiler is needed for the documented workflow; CUDA userspace dependencies come with the locked PyTorch distributions. CPU diagnostics can use `--device cpu` for feature extraction without an NVIDIA driver; this lock still installs the CUDA builds, not a separate CPU-only distribution.
- `warmup-scheduler` is the only sdist-only package in the two locked dependency graphs; it is pure Python and built by uv with the locked setuptools version. SoundFile's target wheels bundle libsndfile for Clotho WAV decoding. External FFmpeg shared libraries are optional for TorchCodec media decoding, not required for the Clotho WAV fallback.
- Windows dataset extraction uses inbox `tar.exe` (libarchive, with .7z support). On Linux the Python setup uses `bsdtar` if present, otherwise it acquires official standalone 7-Zip 25.01 for x86-64 and verifies the GitHub release asset's SHA-256. GNU tar alone cannot read .7z. If GitHub is blocked, make `bsdtar` available (for example, install `libarchive-tools` on Debian/Ubuntu).
- The SLURM scripts in [hpc/](./hpc) are optional Linux cluster examples. Sync the repository environment before submission and ensure `uv`, the project, and resource directories are accessible on compute nodes. If your site requires an account or partition, pass it to `sbatch`.

Check the installed environment with `uv pip check`. An independent resolver check for Linux is `uv sync --locked --dry-run --python-platform x86_64-manylinux_2_28`; it is not a Linux execution test.

## Resources and verification

| Resource | Origin and storage |
| --- | --- |
| Clotho captions, training YAML, text tokenizer, default BART config | Tracked in Git ([data/clotho/](./data/clotho), [settings/](./settings)). Scratch BART reads the checked-in configuration from [facebook/bart-base at aadd2ab0](https://huggingface.co/facebook/bart-base/tree/aadd2ab0ae0c8268c7c9693540e9904811f36177) without a Hub cache. If you explicitly enable pretrained BART, Transformers fetches the tokenizer and model from the same pinned revision by default; a custom local model or explicit revision is also supported. |
| Clotho v2.1 WAVs | The development, validation, and evaluation archives download from [Zenodo record 4783391](https://zenodo.org/records/4783391). Each extracts to `data/clotho/<split>/*.wav`. Clotho metadata CSVs and other release splits are not used by this project. |
| Dasheng, CLAP, BEATs | Official model resources under `pretrained_models/`; managed setup and online/extraction initialization use the same manifest. See [encoder setup and provenance](./ENCODER_MIGRATION.md) for revisions, source files, weights, frontend configuration, paths, and custom overrides. |
| Caption scorer runtime | The lock installs `pycocoevalcap==1.2`. Setup adds Java and the missing SPICE assets under `outputs/evaluation_dependencies/`. See below. |
| Offline features, run logs and checkpoints | Generated under `outputs/`, ignored by Git. Default feature path: `outputs/audio_features/<encoder>/<split>.pt`. Back up experiment directories if you need to retain results or resume training. |

Use the combined setup and check in the README, or work on a single component:

```sh
uv run --locked -m tools.setup_clotho
uv run --locked -m tools.setup_audio_encoders --encoder dasheng
uv run --locked -m tools.setup_caption_evaluation
```

Each module accepts `--check`, which does not write or fetch its resources. Use `uv run --no-sync` instead of `uv run --locked` for a strictly offline check after syncing. Nonzero status means a required item is missing, damaged, or incompatible. Feature verification is separate: run `uv run --no-sync -m tools.cache_audio_features --cache-dir outputs/audio_features --encoder dasheng --check`; add `--check-crc` to read and verify the entire feature archive instead of checking its structure, coverage, identity, and precision only.

### Clotho download and repair

Allow roughly 19 GB for the archives and WAVs, plus temporary room for a split during repair. Setup verifies the tracked captions, the published archive MD5s, and the extracted WAV content. It checks 3,839 development clips and 1,045 each for validation and evaluation. Good WAV copies need no archive; interrupted transfers are resumed, and failed checksum verification after resuming causes a retry from byte zero. If setup reports a modified caption CSV, recover the original from Git or keep the customized CSV in a separate training configuration; setup will not overwrite it.

`tools.setup_clotho` accepts `--split development` (repeatable) and `--data-dir /path/to/clotho`. For a new alternate root, the script copies the tracked captions. Set the three WAV directories and caption CSVs to match in a custom YAML passed to training/extraction with `--config`. Relative Clotho paths anchor at the repository root; absolute paths remain supported.

### Caption metrics

The pinned COCO wheel supplies BLEU-1 through BLEU-4, ROUGE-L, CIDEr, the PTB tokenizer (CoreNLP 3.4.1), METEOR 1.5 and its paraphrase table, and SPICE 1.0 and its companion JARs. The managed setup installs **Eclipse Temurin 11.0.29+7** from Adoptium's GitHub release and **Stanford CoreNLP 3.6.0 code and models** from Maven Central. The checks cover the release archive checksum, the running Java build, the published CoreNLP digests, and scorer assets from the wheel's installed manifest. Installed files are checked before validation, while missing or damaged external JARs can be repaired by rerunning setup. If the wheel itself is damaged, run `uv sync --locked --reinstall-package pycocoevalcap`.

**SPIDEr = (CIDEr + SPICE) / 2** for both aggregate and per-audio metrics. The adapter omits SPICE's optional native LMDB cache to avoid platform-dependent JNI code; the score calculation is unchanged. Leave memory for the Java subprocesses (METEOR has a 2 GiB heap limit and SPICE has an 8 GiB heap limit), training, and any preloaded features.

To use an existing Java 11 executable or cluster module, set `ASE_SDA_JAVA` to its executable and run `uv run --locked -m tools.setup_caption_evaluation --system-java`. Set it with `$env:ASE_SDA_JAVA = 'C:\path\to\java.exe'` in PowerShell or `export ASE_SDA_JAVA=/path/to/java` in a POSIX shell. Java 8-14 is accepted because Nashorn is required; Java 15+ is not compatible with this SPICE release. `SPICE_JAVA` is accepted as a legacy alias. Set `ASE_SDA_EVALUATION_HOME` before setup and scoring if the assembled resources live elsewhere. If old Windows assets are not readable, check their directory permissions or use a fresh evaluation home.

Run the metric regression after setup:

```sh
uv run --no-sync -m unittest discover -s tests -p test_caption_metrics.py -v
```

Normal validation and evaluation require scoring assets. `--skip-validation` and `--smoke` are diagnostic modes; neither selects a scored checkpoint.

#### Optional FENSE research extension

`new_eval_metrics.new_evaluate_metrics` is not used by managed training, validation, or evaluation. It uses the [FENSE upstream source at 9c76bca7](https://github.com/blmoistawinde/fense/tree/9c76bca78e14cdc33c7e6db758fa19bc0d073f09), with additional `sentence-transformers` and `matplotlib` dependencies. The upstream evaluator acquires its default `paraphrase-TinyBERT-L6-v2` SentenceTransformer and the model/tokenizer identified by its [V0.1 base fluency-checker checkpoint](https://github.com/blmoistawinde/fense/releases/tag/V0.1), whose published SHA-256 is `1a719f090af70614bbdb9f9437530b7e133c48cfa4a58d964de0d47fc974a2fa`. Unlike the COCO stack, the extension and its model downloads are **not** part of the verified, locked setup. To investigate it, install the pinned upstream source in a separate research environment (not the locked project environment) with the [upstream installation instructions](https://github.com/blmoistawinde/fense/tree/9c76bca78e14cdc33c7e6db758fa19bc0d073f09#installation). FENSE initialization and scoring have not been verified against this lock.

## Experiments and checkpoints

The entry point uses one Lightning device; it does not shard corpus scoring or manage experiments across distributed ranks. DataLoader workers are independent of device count. Offline `mmap` is the default. Preload mode may need substantial RAM and shared memory for spawned workers, so try mmap with `--num-workers 0` when memory is constrained. See the [Windows CLAP benchmark](./OFFLINE_FEATURE_BENCHMARK.md).

Replace the paths below with the printed experiment ID and selected checkpoint from `checkpoints/selection.json`:

```sh
uv run --locked lightningTrain.py --checkpoint outputs/experiments/EXPERIMENT_ID/checkpoints/last.ckpt --epochs 120
uv run --locked lightningTrain.py --init-weights outputs/experiments/EXPERIMENT_ID/checkpoints/SELECTED.ckpt --encoder dasheng --feature-mode offline
uv run --locked lightningTrain.py --mode validate --checkpoint outputs/experiments/EXPERIMENT_ID/checkpoints/SELECTED.ckpt
uv run --locked lightningTrain.py --mode evaluate --checkpoint outputs/experiments/EXPERIMENT_ID/checkpoints/SELECTED.ckpt
```

Resuming with `--checkpoint` keeps the same experiment and restores optimizer and scheduler state. `--epochs` is the total epoch budget. `--init-weights` instead creates a fresh run with compatible non-encoder tensors. Older checkpoints without experiment provenance may be used for warm starts or explicitly with their original `--config` for standalone validation. Held-out evaluation always requires a validation-selected checkpoint and its recorded beam size.

The historical `label_tagging.py` and exploratory `test.py`, `tools/dataset.py`, `tools/config_loader.py`, and `tools/loss.py` are outside the managed Clotho entry points. They refer to earlier model code and optional dependencies/inputs that are not distributed with this repository. AudioCaps and WavCaps are not prerequisites; the remaining dataset helpers for them are not used by managed training.

## What has been checked

The lock was regenerated with uv and inspected for both wheel targets; locked dry-runs passed for Windows and Linux. Existing Windows artifacts were used to verify Clotho contents and score captions, initialize all three encoders without a preexisting user-wide Hub cache, and extract/verify a small sample cache. No full clean-machine install, fresh external download of large assets, Linux runtime validation, full cache regeneration, or training experiment was performed.
