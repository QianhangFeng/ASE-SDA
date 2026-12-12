# ASE-SDA: From Source Code to Training with Offline Features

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

**Extraction and training must use the same encoder, model ID/revision, BEATs checkpoint, sample rate, and audio window/truncation settings.** If extraction uses `--model-name` for a local model, pass the same path to training with `--encoder-model`. Changing the source audio or relevant settings invalidates its cached record. Offline mode requires a frozen audio backbone and `audio_args.random_crop: false`. With the current default `data_args.use_spec: true`, training still reads waveforms for spectrogram augmentation, so “offline” does not mean that audio files are never read. See [ENCODER_MIGRATION.md](./ENCODER_MIGRATION.md) for more cache details.

## 4. Train Using Precomputed Features

Preflight (only a few batches; **not a full training run**):

```powershell
uv run --locked lightningTrain.py --mode train --encoder dasheng --feature-mode offline --offline-cache-root outputs/audio_features --smoke --num-workers 0
```

Full experiment (first extract the development, validation, and evaluation splits; install `coco_caption` and Java to enable SPIDEr validation):

```powershell
uv run --locked lightningTrain.py --mode train --encoder dasheng --feature-mode offline --offline-cache-root outputs/audio_features
```

If the SPIDEr evaluation dependencies are not installed yet, you can temporarily use `--skip-validation`. This saves only the latest training state and cannot select the best model on the validation loader:

```powershell
uv run --locked lightningTrain.py --mode train --encoder dasheng --feature-mode offline --offline-cache-root outputs/audio_features --skip-validation
```

Add `--epochs 3 --batch-size 2 --num-workers 0 --exp-name my_run` to override those defaults. To resume training from a Lightning checkpoint for the same encoder, pass `--checkpoint outputs/<run>/models/<checkpoint>.ckpt`. To run validation separately, use `--mode validate --checkpoint ...`. The `--init-weights` option transfers only compatible non-audio-encoder parameters; it does **not** restore the full training state.

## 5. Experiment Settings, Logs, and Checkpoints

The defaults are in [settings/settings.yaml](./settings/settings.yaml): experiment name `val_1`, random seed 42, 100 epochs, training and validation batch size 8, and 8 DataLoader workers. The default encoder is Dasheng with a frozen audio backbone. The semantic encoder is a two-layer Q-Former with 32 query tokens. Mixup and spectrogram augmentation are enabled during training. The optimizer is AdamW with a base learning rate of `4e-6`, a Q-Former learning rate of `1e-4`, and weight decay of `1e-6`. Training uses one device, automatically selects the accelerator, and uses 32-bit precision. The implemented learning-rate schedule is **StepLR (multiply by 0.1 every 10 epochs) with a 5-epoch warmup**. Although the configuration contains `scheduler: cosine`, the current implementation does not use that field to select a cosine scheduler.

Training combines Clotho **development + validation**. Both the validation and test loaders in the code use **evaluation**; there is no separately held-out test split beyond that loader behavior.

Each run is written to `outputs/<exp_name>_<encoder>_lr_<lr>_batch_<batch-size>_seed_<seed>/`. For example, the default offline Dasheng run uses `outputs/val_1_dasheng_lr_4e-06_batch_8_seed_42/`. Its contents include:

| Path | Contents |
| --- | --- |
| `models/epoch=XX-spider=Y.YYYY.ckpt` | With full validation, Lightning keeps the top two checkpoints by SPIDEr. Early stopping has a patience of 10 validation epochs. |
| `models/last.ckpt` | With `--smoke` or `--skip-validation`, the last checkpoint is saved instead; SPIDEr is not computed or used to select a model. |
| `logging/<exp_name>/version_N/metrics.csv` | Lightning CSVLogger metrics. Full validation primarily logs `spider`; the current training step does not log `train_loss`. |
| `logging/<exp_name>/version_N/captions_epochXX.csv` | Generated captions from each full validation epoch. This file is not written for smoke runs or when validation is skipped. |

Logs from `--mode validate` go under `validation/` in the same experiment directory. Git ignores `outputs/`, including the feature cache and checkpoints, so back up any checkpoints you need to keep.
