# ASE-SDA: Clotho Audio Captioning

Run these commands from the repository root. The project includes the three Clotho caption CSVs and the default text tokenizer and BART configuration. Raw audio, encoder weights, evaluation runtimes, and feature caches are downloaded or generated locally.

## Setup on Windows or Linux

Install [uv](https://docs.astral.sh/uv/getting-started/installation/) and an NVIDIA driver compatible with CUDA 12.8. The same lock targets CPython 3.12 on Windows x86-64 and glibc Linux x86-64. See [SETUP.md](./SETUP.md) for system requirements, exact resource versions, and alternatives.

```sh
git clone https://github.com/charinim/ASE-SDA.git
cd ASE-SDA
uv python install 3.12
uv sync --locked
uv run --locked -m tools.setup_resources
uv run --no-sync -m tools.setup_resources --check
```

Setup prepares [Clotho v2.1](https://zenodo.org/records/4783391), Dasheng, CLAP, BEATs, and the Java resources required for caption scoring. Add `--encoder dasheng` to setup and check if you only need Dasheng. Rerunning setup reuses valid files and resumes interrupted downloads. The check is read-only and works without network access after syncing the environment.

## Precompute features and train

```sh
uv run --locked -m tools.cache_audio_features --cache-dir outputs/audio_features --encoder dasheng --storage-dtype fp32
uv run --no-sync -m tools.cache_audio_features --cache-dir outputs/audio_features --encoder dasheng --check
uv run --locked lightningTrain.py --encoder dasheng --feature-mode offline --exp-name dasheng_baseline
```

Replace `dasheng` with `clap` or `beats`, repeat `--encoder` for selected backbones, or omit it from extraction and cache verification to process all three. Each split is atomically published as one `<encoder>/<split>.pt` file. Offline training reads the caption CSVs and those files without opening WAVs or loading pretrained audio backbones. For preview extraction, alternate storage precision, legacy cache migration, and custom encoder settings, see [ENCODER_MIGRATION.md](./ENCODER_MIGRATION.md).

Training uses Clotho **development** for optimization and **validation** to select the beam size and best checkpoint by SPIDEr. **Evaluation** is held out until after selection. Logs, configuration, and checkpoints are kept under `outputs/experiments/<experiment-id>/`; see [SETUP.md](./SETUP.md#experiments-and-checkpoints) for resume, warm-start, and standalone scoring commands.
