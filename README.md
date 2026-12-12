# ASE-SDA: Clotho Audio Captioning

This project trains an audio captioner on Clotho with one of three pretrained audio encoders: Dasheng, CLAP, or BEATs. The standard setup prepares all three encoders and caches their features for all three Clotho splits.

## 1. Clone and install

Install Git, [uv](https://docs.astral.sh/uv/getting-started/installation/), and, for GPU runs, an NVIDIA driver compatible with CUDA 12.8. The lock targets CPython 3.12 on Windows x86-64 and glibc Linux x86-64. Check [system requirements, storage, and verification status](./SETUP.md) before starting.

```sh
git clone --branch feature/encoder-v2 https://github.com/charinim/ASE-SDA.git
cd ASE-SDA
uv python install 3.12
uv sync --locked --python 3.12
uv pip check
```

Use the branch containing this guide and the managed setup tools, not the repository's older default branch. Run the remaining commands from the clone root. The sync creates `.venv/` from `uv.lock`; you do not need to activate it or copy an existing environment.

## 2. Download and check resources

```sh
uv run --no-sync -m tools.setup_resources
uv run --no-sync -m tools.setup_resources --check
```

Setup downloads and extracts Clotho v2.1 WAVs for development, validation, and evaluation (the caption CSVs are tracked in Git). It also acquires the pinned assets for all three encoders, the Java runtime, and the external COCO/SPICE dependencies. It reuses verified local assets when present; no previous Hugging Face cache, separate `coco_caption/` checkout, or manually installed Java is required. After setup, the resource check needs no network access.

## 3. Build and check all offline features

If this checkout already holds the pre-pinning Clotho archives, [check whether they can be migrated](./ENCODER_MIGRATION.md#audited-pre-pinning-clotho-archives) before running extraction. A migrated cache lives in a separate root; pass that path as `--offline-cache-root` when training.

```sh
uv run --no-sync -m tools.cache_audio_features --cache-dir outputs/audio_features --storage-dtype fp32
uv run --no-sync -m tools.cache_audio_features --cache-dir outputs/audio_features --storage-dtype fp32 --check --check-crc
```

These commands build and check nine consolidated archives: three encoders × three splits. Verification checks clip coverage, extraction identity, and precision; `--check-crc` also reads and checks the CRC of every archive member. The [directory layout](./SETUP.md#expected-directory-layout) shows the outputs.

If you only need one encoder, add `--encoder dasheng` (or `clap` or `beats`) to both resource commands and both feature commands. This still prepares all Clotho splits and the scoring stack. For cache formats, custom encoders, and migration, see [ENCODER_MIGRATION.md](./ENCODER_MIGRATION.md).

## 4. Train and evaluate

```sh
uv run --no-sync lightningTrain.py --mode train --feature-mode offline --exp-name clotho_offline
```

Each run uses one encoder (Dasheng in the default YAML; add `--encoder clap` or `--encoder beats` to use another). Training optimizes on **development**. It selects the decoding beam and best checkpoint by SPIDEr on **validation**, then automatically evaluates that checkpoint and beam on the held-out **evaluation** split.

To rerun just the held-out evaluation, find the printed experiment UUID and open `outputs/experiments/EXPERIMENT_ID/checkpoints/selection.json`. The `checkpoint` field is relative to that experiment directory. Replace `EXPERIMENT_ID` and `SELECTED.ckpt` below with the UUID and selected filename, not `last.ckpt`:

```sh
uv run --no-sync lightningTrain.py --mode evaluate --checkpoint "outputs/experiments/EXPERIMENT_ID/checkpoints/SELECTED.ckpt"
```

This creates a new evaluation run under the same experiment. New runs recreate the pipeline, not historical logs, checkpoints, or scores. Keep the whole experiment directory if you need to resume or reevaluate it later. See [SETUP.md](./SETUP.md#what-can-be-reconstructed) for reproducibility limits and [checkpoint handling](./SETUP.md#experiments-and-checkpoints).
