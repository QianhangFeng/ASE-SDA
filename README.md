# ASE-SDA: Clotho Audio Captioning

This project performs automatic audio captioning with the Clotho dataset. Run all commands below from the **repository root**. The Git repository includes the `clotho_captions_*.csv` files for all three splits, but **does not include the audio, pretrained audio-model weights, or feature caches**.

## 1. Environment

The locked environment targets **Python 3.12 on Windows with PyTorch 2.11.0 + CUDA 12.8**. Use an NVIDIA driver compatible with CUDA 12.8. For a different OS or PyTorch build, see [SETUP.md](./SETUP.md).

```powershell
git clone https://github.com/charinim/ASE-SDA.git
cd ASE-SDA
uv python install 3.12
uv sync --locked
uv run --locked -m tools.setup_caption_evaluation
```

The last command installs the pinned Java runtime and SPICE resources. It is part of the normal setup for SPIDEr-based training and evaluation. See [SETUP.md](./SETUP.md#2-caption-metrics) for versions, a system-Java option, and troubleshooting.

## 2. Download the Clotho Audio

The three audio archives come from the [Clotho v2.1 Zenodo record](https://zenodo.org/records/4783391). The caption CSV files are already in the repository, so you do not need to download them again. The following PowerShell commands download approximately 7 GB of archives into `data/clotho/`; rerun them to resume an interrupted download. They use the Windows `tar.exe` to extract `.7z` files. If your `tar.exe` does not support `.7z`, install [7-Zip](https://www.7-zip.org/) and replace the extraction command with `7z x $path '-odata/clotho' -y`.

```powershell
New-Item -ItemType Directory -Force data/clotho | Out-Null
$base = 'https://zenodo.org/api/records/4783391/files'
$md5 = @{
    development = 'c8b05bc7acdb13895bb3c6a29608667e'
    validation  = '7dba730be08bada48bd15dc4e668df59'
    evaluation  = '4569624ccadf96223f19cb59fe4f849f'
}
foreach ($split in @('development', 'validation', 'evaluation')) {
    $archive = "clotho_audio_$split.7z"
    $path = "data/clotho/$archive"
    if (!(Test-Path $path) -or (Get-FileHash $path -Algorithm MD5).Hash.ToLowerInvariant() -ne $md5[$split]) {
        curl.exe -fL --retry 5 -C - -o $path "$base/$archive/content"
        if ($LASTEXITCODE -ne 0) { throw "Download failed: $archive" }
    }
    if ((Get-FileHash $path -Algorithm MD5).Hash.ToLowerInvariant() -ne $md5[$split]) { throw "Checksum mismatch: $archive" }
    tar.exe -xf $path -C data/clotho
    if ($LASTEXITCODE -ne 0) { throw "Extraction failed: $archive" }
}
```

Each archive already contains its split directory. Extract into `data/clotho/`, not into another directory named after the split. The resulting layout should be:

```text
data/clotho/
  development/*.wav
  validation/*.wav
  evaluation/*.wav
  clotho_captions_development.csv
  clotho_captions_validation.csv
  clotho_captions_evaluation.csv
```

For example, run `Get-ChildItem data/clotho/development -Filter *.wav | Measure-Object` to confirm that audio files are present. The download script checks each archive against its Zenodo MD5 checksum. Paths are configured in [settings/settings.yaml](./settings/settings.yaml) and resolved relative to the repository root; absolute paths can be used on a cluster.

## 3. Precompute and Save Audio Features

Start with **Dasheng**. The first extraction downloads `mispeech/dasheng-base`; use `--model-name` to point to an existing model directory. Use a separate cache root for the optional two-clip preflight, then run the full extraction without `--limit`:

```powershell
uv run --locked -m tools.cache_audio_features --cache-dir outputs/audio_features_preview --encoder dasheng --limit 2 --batch-size 2 --num-workers 0
uv run --locked -m tools.cache_audio_features --cache-dir outputs/audio_features --encoder dasheng --batch-size 8 --num-workers 4 --storage-dtype fp32
```

Extraction uses CUDA when available; use `--device cpu` to override it. Omit `--split` to process all three splits, or repeat `--split` to choose specific ones. Replace `dasheng` with `clap` or `beats`, repeat `--encoder`, or omit it to process all three. **BEATs extraction** needs the official source on `PYTHONPATH` and `--beats-checkpoint` pointing to the official weights; see [ENCODER_MIGRATION.md](./ENCODER_MIGRATION.md).

Training reads `outputs/audio_features/<encoder>/<split>.pt` directly: one contiguous token tensor plus clip IDs, offsets, masks and encoder/preprocessing metadata per split. An audio clip's five captions share the same feature slice. Extraction resumes from valid per-audio staging records; once the complete split passes validation, it atomically publishes the consolidated file. Those staging records are not read by training. Allow disk space for the staging records and temporary copies during consolidation.

To migrate existing per-audio `.pt` files without running the encoders, add `--migrate-only`. By default the command migrates records already in `--cache-dir`; pass `--legacy-cache-dir` if they are elsewhere:

```powershell
uv run --locked -m tools.cache_audio_features --migrate-only --cache-dir outputs/audio_features --encoder dasheng
```

**Extraction, migration, and training compatibility settings must match**, including encoder, model ID/revision, BEATs checkpoint identity, and preprocessing. If extraction used `--model-name`, use the same value with `--encoder-model` for training. Offline mode requires a frozen backbone, disables waveform-only augmentation, and does not read WAV files or load pretrained audio backbones. Missing or incompatible features fail explicitly. For storage precision and migration details, see [ENCODER_MIGRATION.md](./ENCODER_MIGRATION.md).

## 4. Train Using Precomputed Features

Train with all three consolidated splits and the evaluation dependencies installed:

```powershell
uv run --locked lightningTrain.py --encoder dasheng --feature-mode offline --offline-loading mmap --exp-name dasheng_baseline
```

`mmap` is the default; the OS pages feature tensors into memory as needed. Use `--offline-loading preload` (or set `audio_encoder_args.offline_loading: preload`) to load complete split tensors into CPU memory. Preload shares the large tensors across spawned DataLoader workers; ensure sufficient RAM and use `--num-workers 0` if shared memory is constrained. `--batch-size`, `--num-workers`, and `--epochs` override the YAML. Set the warmup below the epoch count for a short scored run.

For a first Windows run, try mmap with `--num-workers 0`. The [measured CLAP benchmark](./OFFLINE_FEATURE_BENCHMARK.md) compares worker startup, CPU and GPU throughput, memory, and I/O across all three loading strategies.

For a diagnostic pipeline check against the optional preview cache, use `--smoke`. It runs caption generation but no metrics, best-checkpoint selection, or held-out evaluation. `--skip-validation` explicitly skips the entire validation stage. Neither flag is needed once the normal setup is complete.

```powershell
uv run --locked lightningTrain.py --encoder dasheng --feature-mode offline --offline-cache-root outputs/audio_features_preview --smoke --batch-size 2 --num-workers 0
```

### Resume, warm-start, validate, or evaluate

```powershell
$experiment = 'outputs/experiments/<experiment-id>'  # use the ID printed by training
$last = Join-Path $experiment 'checkpoints/last.ckpt'
$selection = Get-Content -Raw (Join-Path $experiment 'checkpoints/selection.json') | ConvertFrom-Json
$best = Join-Path $experiment $selection.checkpoint

uv run --locked lightningTrain.py --checkpoint $last --epochs 120
uv run --locked lightningTrain.py --init-weights $best --encoder dasheng --feature-mode offline --exp-name dasheng_warm_start
uv run --locked lightningTrain.py --mode validate --checkpoint $best
uv run --locked lightningTrain.py --mode evaluate --checkpoint $best
```

`--checkpoint` in train mode restores Lightning model, optimizer, scheduler, and callback state in the **same experiment**. `--epochs` is the total epoch limit, not a number of additional epochs; the saved scheduler state is restored rather than restarted. `--init-weights` transfers compatible non-encoder tensors into a **new experiment** and starts a fresh training state. Resume and standalone commands default to the resolved config of the checkpoint's training invocation. See [SETUP.md](./SETUP.md#4-older-checkpoints) for checkpoints that predate experiment IDs.

## 5. Experiment Settings, Logs, and Checkpoints

Each launch prints its UUID. `exp_name` is a label only; identical launches do not share directories. The defaults, including optimizer, scheduler, and DataLoader settings, are in [settings/settings.yaml](./settings/settings.yaml).

| Path | Contents |
| --- | --- |
| `config.yaml`, `metadata.json` | Original resolved config and experiment ID, label, encoder, seed, UTC creation time, Git commit (when available), and warm-start source. |
| `checkpoints/` | `last.ckpt` for resuming and, with full validation, the top two checkpoints by validation SPIDEr. `selection.json` points to the winning checkpoint. |
| `logging/<run-id>/` | Fit or resume config and provenance; `csv/metrics.csv` contains train and validation metrics. |
| `validation/<run-id>/` | Fit-time validation caption CSVs, or a standalone validation invocation with its own config, checkpoint provenance, captions and `csv/metrics.csv`. |
| `evaluation/<run-id>/` | Automatic or standalone held-out invocation, with checkpoint provenance, config, captions and `csv/metrics.csv`. |

Clotho **development** is used for optimization, **validation** for SPIDEr-based early stopping and selection of beam size and checkpoint, and **evaluation** only after selection. The selected beam travels with its checkpoint. Standalone evaluation requires the validation-selected checkpoint and never sweeps beams. Git ignores `outputs/`; back up the entire experiment directory to retain checkpoints and their configuration/provenance.
