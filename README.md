# ASE-SDA: From Source Code to Training with Offline Features

For the source-level findings, before/after data flow, encoder mask table, and
executed verification, see [TRAINING_PIPELINE_AUDIT.md](./TRAINING_PIPELINE_AUDIT.md).

This project performs automatic audio captioning with the Clotho dataset. Run all commands below from the **repository root**. The Git repository includes the `clotho_captions_*.csv` files for all three splits, but **does not include the audio, pretrained audio-model weights, or feature caches**.

## 1. Environment

The root-level `pyproject.toml` and `uv.lock` were created from the packages installed in the current development `.venv`. The `venv-snapshot` group is enabled by default to retain its additional packages. This snapshot targets **Python 3.12 on Windows with PyTorch 2.11.0 + CUDA 12.8**. Running `uv sync --locked --dry-run` against the original `.venv` reported no changes. You need an NVIDIA driver compatible with this CUDA build. For CPU-only use, another CUDA version, or Linux, adjust the PyTorch versions and package index in `pyproject.toml` and regenerate the lock with `uv lock`; do not assume this environment snapshot is portable unchanged.

```powershell
git clone https://github.com/charinim/ASE-SDA.git
cd ASE-SDA
uv python install 3.12
uv sync --locked
```

The examples below use `uv run --locked` to invoke the project environment. If `.venv` is already activated, you can use `python` instead. `requirements.txt` is an older, broadly versioned dependency list, not an exact snapshot of the current `.venv`. Its `gensim`, `matplotlib`, and `scikit-image` packages were not installed in the original `.venv` and are therefore not included in that snapshot. Full SPIDEr evaluation also requires the external `coco_caption` package, Java, and the relevant evaluation dependencies; see [SETUP.md](./SETUP.md#2-caption-metrics-coco_caption). Until those are installed, you can train with `--skip-validation`, but that will not select a best checkpoint by SPIDEr.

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

Start with the default **Dasheng** encoder to check the workflow. The first extraction needs internet access to download `mispeech/dasheng-base`; alternatively, use `--model-name` to point to a model directory already downloaded locally. First extract two clips from each split as a preflight, then run the full job without `--limit`:

```powershell
uv run --locked -m tools.cache_audio_features --cache-dir outputs/audio_features --encoder dasheng --split development --split validation --split evaluation --limit 2 --batch-size 2 --num-workers 0
uv run --locked -m tools.cache_audio_features --cache-dir outputs/audio_features --encoder dasheng --split development --split validation --split evaluation --batch-size 8 --num-workers 4 --storage-dtype fp32
```

Extraction uses CUDA when available and otherwise uses the CPU; pass `--device cpu` to select it explicitly. You can replace `dasheng` with `clap` or `beats`, or repeat `--encoder` to process several encoders. With no `--encoder`, the script processes all three. **BEATs additionally requires** an official pretrained checkpoint supplied with `--beats-checkpoint /path/to/BEATs_iter3.pt` and the official `microsoft/unilm/beats` code on `PYTHONPATH`. Default model IDs for CLAP and Dasheng are defined in [models/encoder_specs.py](./models/encoder_specs.py).

The unprojected features for each audio file are saved as `.pt` files under `outputs/audio_features/<encoder>/<split>/<hash-prefix>/<audio-path-hash>.pt`. An audio clip's five captions share one feature record. A repeated run skips valid cached records; use `--overwrite` to recompute them. The script reports written, skipped, and failed counts, token lengths, dimensions, and other statistics. It exits with a nonzero status if any audio file fails.

**Extraction and training must use the same encoder, model ID/revision, BEATs checkpoint identity, sample rate, and audio window/truncation settings.** If extraction uses `--model-name` for a local model, pass the same path to training with `--encoder-model`. Changing relevant settings invalidates its cached record. Offline mode requires a frozen audio backbone. It ignores audio-only augmentation settings (`random_crop`, `mixup`, and `use_spec`) and never reads WAV files or loads audio-backbone weights. A missing or incompatible cache record is an error, not an online fallback. See [ENCODER_MIGRATION.md](./ENCODER_MIGRATION.md) for cache details.

## 4. Train Using Precomputed Features

Preflight (only a few batches; **not a full training run**):

```powershell
uv run --locked lightningTrain.py --mode train --encoder dasheng --feature-mode offline --offline-cache-root outputs/audio_features --smoke --num-workers 0
```

Full experiment (first extract all three splits; install `coco_caption` and Java to enable SPIDEr-based selection and final evaluation):

```powershell
uv run --locked lightningTrain.py --mode train --encoder dasheng --feature-mode offline --offline-cache-root outputs/audio_features
```

If the SPIDEr dependencies are not installed yet, `--skip-validation` is available for diagnostic training only. It saves only the latest training state; it cannot select a best model or run the final evaluation:

```powershell
uv run --locked lightningTrain.py --mode train --encoder dasheng --feature-mode offline --offline-cache-root outputs/audio_features --skip-validation
```

Add `--epochs 3 --batch-size 2 --num-workers 0 --exp-name my_run` to override those defaults. To resume training from a Lightning checkpoint for the same encoder, pass `--checkpoint outputs/<run>/models/<checkpoint>.ckpt`. To run validation separately, use `--mode validate --checkpoint ...`; to evaluate a validation-selected checkpoint separately, use `--mode evaluate --checkpoint ...`. A normal training run automatically loads its validation-selected best checkpoint for final evaluation, after fitting ends. The `--init-weights` option transfers only compatible non-audio-encoder parameters; it does **not** restore the full training state.

## 5. Experiment Settings, Logs, and Checkpoints

The defaults are in [settings/settings.yaml](./settings/settings.yaml): experiment name `val_1`, random seed 42, 100 epochs, training and validation batch size 8, and 8 DataLoader workers. The default encoder is Dasheng with a frozen audio backbone. The semantic encoder is a two-layer Q-Former with 32 query tokens. In online mode, mixup and spectrogram augmentation are enabled during training; offline mode disables both. The optimizer is AdamW with a base learning rate of `4e-6`, a Q-Former learning rate of `1e-4`, and weight decay of `1e-6`. Training uses one device, automatically selects the accelerator, and uses 32-bit precision. `optim_args.scheduler` selects `cosine` (default) or `step`; `scheduler_interval` selects epoch or optimizer-step updates. The default is a two-epoch linear warmup followed by cosine decay across the remaining epochs to `min_lr: 0`. For `step`, configure `step_size` and `gamma`; `min_lr` applies only to cosine. Scheduler and optimizer state are restored together when resuming a same-architecture Lightning checkpoint.

The splits are disjoint by role: Clotho **development** is used only for optimization, **validation** for SPIDEr-based early stopping, beam-size selection, and best-checkpoint selection, and **evaluation** only once training and selection have completed. The validation-selected beam size is stored with the checkpoint, so evaluation does not tune decoding on held-out data. `--smoke` runs a one-epoch pipeline check without full SPIDEr scoring or final evaluation; it sets warmup length to zero for that one epoch only.

Each run is written to `outputs/<exp_name>_<encoder>_lr_<lr>_batch_<batch-size>_seed_<seed>/`. For example, the default offline Dasheng run uses `outputs/val_1_dasheng_lr_4e-06_batch_8_seed_42/`. Its contents include:

| Path | Contents |
| --- | --- |
| `models/epoch=XX-val_spider=Y.YYYY.ckpt` | With full validation, Lightning keeps the top two checkpoints by validation SPIDEr. Early stopping has a patience of 10 validation epochs. |
| `models/last.ckpt` | With `--smoke` or `--skip-validation`, the last checkpoint is saved instead; SPIDEr is not computed or used to select a model. |
| `logging/<exp_name>/version_N/metrics.csv` | Lightning CSVLogger training-step and epoch losses, validation loss/SPIDEr, parameter-group learning rates, global step, and epoch. |
| `logging/<exp_name>/version_N/val_captions_epochXX.csv` | Generated captions from each full validation epoch. This file is not written for smoke runs or when validation is skipped. |
| `evaluation/<exp_name>/version_N/metrics.csv` | Final evaluation metrics from the validation-selected best checkpoint, separate from training/validation logs. |
| `evaluation/<exp_name>/version_N/eval_captions_epochXX.csv` | Final evaluation captions and references. |

Logs from `--mode validate` go under `validation/` in the same experiment directory. Git ignores `outputs/`, including the feature cache and checkpoints, so back up any checkpoints you need to keep.
