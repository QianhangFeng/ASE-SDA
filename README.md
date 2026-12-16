# ASE-SDA: Clotho Audio Captioning

This project trains an audio captioner on Clotho with one of three pretrained audio encoders: Dasheng, CLAP, or BEATs. The standard setup prepares all three encoders and caches their features for all three Clotho splits.

## 1. Clone and install

Install Git, [uv](https://docs.astral.sh/uv/getting-started/installation/), and, for GPU runs, an NVIDIA driver compatible with CUDA 12.8. The lock targets CPython 3.12 on Windows x86-64 and glibc Linux x86-64. Check [system requirements, storage, and verification status](./docs/SETUP.md) before starting.

```sh
git clone https://github.com/charinim/ASE-SDA.git
cd ASE-SDA
uv python install 3.12
uv sync --locked --python 3.12
uv pip check
```

Run the remaining commands from the clone root. The sync creates `.venv/` from `uv.lock`; you do not need to activate it or copy an existing environment.

## 2. Download and check resources

```sh
uv run --no-sync -m tools.setup_resources
uv run --no-sync -m tools.setup_resources --check
```

Setup downloads and extracts Clotho v2.1 WAVs for development, validation, and evaluation (the caption CSVs are tracked in Git). It also acquires the pinned assets for all three encoders, the Java runtime, and the external COCO/SPICE dependencies. It reuses verified local assets when present; no previous Hugging Face cache, separate `coco_caption/` checkout, or manually installed Java is required. After setup, the resource check needs no network access.

## 3. Build and check all offline features

If this checkout already holds the pre-pinning Clotho archives, [check whether they can be migrated](./docs/ENCODER_MIGRATION.md#audited-pre-pinning-clotho-archives) before running extraction. A migrated cache lives in a separate root; pass that path as `--offline-cache-root` when training.

```sh
uv run --no-sync -m tools.cache_audio_features --cache-dir outputs/audio_features --storage-dtype fp32
uv run --no-sync -m tools.cache_audio_features --cache-dir outputs/audio_features --storage-dtype fp32 --check --check-crc
```

These commands build and check nine consolidated archives: three encoders × three splits. Verification checks clip coverage, extraction identity, and precision; `--check-crc` also reads and checks the CRC of every archive member. The [directory layout](./docs/SETUP.md#expected-directory-layout) shows the outputs.

If you only need one encoder, add `--encoder dasheng` (or `clap` or `beats`) to both resource commands and both feature commands. This still prepares all Clotho splits and the scoring stack. For cache formats, custom encoders, and migration, see [ENCODER_MIGRATION.md](./docs/ENCODER_MIGRATION.md).

## 4. Train and evaluate

```sh
uv run --no-sync lightningTrain.py --mode train --feature-mode offline --exp-name clotho_offline
```

Each run uses one encoder (Dasheng in the default YAML; add `--encoder clap` or `--encoder beats` to use another). Training optimizes on **development**. It selects the decoding beam and best checkpoint by SPIDEr on **validation**, then automatically evaluates that checkpoint and beam on the held-out **evaluation** split.

The training progress bar shows loss and validation SPIDEr. At the end, the terminal shows the held-out scores and prints where to find the training metrics CSV, the selected checkpoint, and the evaluation metrics and per-clip captions. For a short scored run, add `--epochs 1 --no-warmup`; unlike `--smoke`, this still runs validation scoring and held-out evaluation.

### Caption your own audio

Pass the experiment ID printed by training to use its validation-selected checkpoint:

```sh
uv run --no-sync -m tools.caption_audio --experiment EXPERIMENT_ID "path/to/audio.wav" --output outputs/my_captions.csv
```

The command prints one caption per input audio file. Omit `--output` if you do not need a CSV, or use `--checkpoint PATH` instead of `--experiment` to name a specific checkpoint. Captioning new audio uses the matching encoder weights even if training used an offline feature cache; it does not need Clotho files or Java.

### Rerun held-out evaluation

To rerun just the held-out evaluation, find the printed experiment UUID and open `outputs/experiments/EXPERIMENT_ID/checkpoints/selection.json`. The `checkpoint` field is relative to that experiment directory. Replace `EXPERIMENT_ID` and `SELECTED.ckpt` below with the UUID and selected filename, not `last.ckpt`:

```sh
uv run --no-sync lightningTrain.py --mode evaluate --checkpoint "outputs/experiments/EXPERIMENT_ID/checkpoints/SELECTED.ckpt"
```

This creates a new evaluation run under the same experiment. New runs recreate the pipeline, not historical logs, checkpoints, or scores. Keep the whole experiment directory if you need to resume or reevaluate it later. See [SETUP.md](./docs/SETUP.md#what-can-be-reconstructed) for reproducibility limits and [checkpoint handling](./docs/SETUP.md#experiments-and-checkpoints).

## Configure training

Edit [settings/settings.yaml](./settings/settings.yaml), or copy it and pass the copy with `--config` for a new experiment. `optim_args` configures AdamW: `lr` is the base rate for trainable downstream parameters, and `qformer_lr` is the base rate for the Q-Former and its learnable queries. The defaults are `4e-6` and `1e-4`, respectively. Both groups use `weight_decay: 1e-6`, `betas: [0.9, 0.999]`, and `eps: 1e-8`. Frozen parameters are excluded. If you select the BART semantic encoder instead of the Q-Former, only the downstream group is used.

Choose a strategy under `optim_args.scheduler`:

| `type` | Behavior | Options specific to this type |
| --- | --- | --- |
| `constant` | Keeps each group's base rate fixed after any warmup | None |
| `cosine` | Anneals each group's rate to its floor over the remaining planned training | `min_lr` for a shared absolute floor, or `min_lr_factor` for a fraction of each group's own base rate |
| `step` | Multiplies each group's rate by the decay factor at fixed intervals after any warmup | `step_size` for the interval, `gamma` for the factor |

Each strategy works with or without linear warmup. Set `interval: epoch` to update at epoch boundaries, or `interval: step` to advance only on successful optimizer updates, not on microbatches or updates skipped due to mixed-precision overflow. `warmup.duration` uses the same unit; `warmup.start_factor` is the fraction of each group's base rate used at the start. To disable warmup, set `warmup: {enabled: false}`. For example, to keep the configured rates fixed from the first update, replace the `scheduler` block with:

```yaml
scheduler:
  type: constant
  interval: epoch
  warmup: {enabled: false}
```

The default is two epochs of linear warmup starting at one third of each group's base LR, then cosine annealing toward zero over the remainder of the 100-epoch budget. `training.gradient_clip_norm: 2.0` caps the gradient norm before optimizer updates; set it to `null` to disable clipping. `training.accumulate_grad_batches` defaults to `1`; increasing it collects multiple microbatches before each optimizer update.

The experiment records its resolved configuration and effective optimizer and scheduler settings. The training CSV records the actual `lr/qformer` and `lr/downstream` values for the groups present. Use `--checkpoint` to resume with the saved optimizer, scheduler, and training progress. Use `--init-weights` to start a new experiment from compatible weights with a new optimization configuration.

## Documentation

More detail lives in [docs/](./docs):

- [SETUP.md](./docs/SETUP.md): system requirements, storage, directory layout, and reproducibility limits.
- [ENCODER_MIGRATION.md](./docs/ENCODER_MIGRATION.md): how the three encoders produce tokens, the offline feature cache format, and cache migration.
- [OFFLINE_FEATURE_BENCHMARK.md](./docs/OFFLINE_FEATURE_BENCHMARK.md): speed and memory comparison of the offline feature loaders.
- [TRAINING_PIPELINE_AUDIT.md](./docs/TRAINING_PIPELINE_AUDIT.md): historical audit of the training pipeline refactor.
