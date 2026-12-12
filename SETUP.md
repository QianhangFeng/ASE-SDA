# Environment and evaluation setup

Run these commands from the repository root. See the [README](./README.md) for Clotho downloads, offline feature migration, and the experiment commands.

## 1. Python environment

The checked-in [UV lock](./uv.lock) targets Windows x64, Python 3.12, and PyTorch 2.11 with CUDA 12.8. Install [uv](https://docs.astral.sh/uv/getting-started/installation/) and an NVIDIA driver that supports that build, then run:

```powershell
uv python install 3.12
uv sync --locked
uv run --locked -m tools.setup_caption_evaluation
```

For Linux, macOS, or a CPU-only environment, use the PyTorch build and package index for your platform. The CUDA-pinned lock is not a portable substitute for that step; adapt the PyTorch entries in [pyproject.toml](./pyproject.toml) and regenerate the lock for the target environment. The Java setup command can also be run with `python -m tools.setup_caption_evaluation` in an already activated environment containing the pinned `pycocoevalcap` version.

## 2. Caption metrics

The project uses `pycocoevalcap==1.2` for the COCO scorer implementations and JARs. The local adapter uses audio IDs without needing the old DCASE checkout or modifying installed third-party files. The pinned wheel supplies the PTB tokenizer, METEOR 1.5 and its paraphrase table, and SPICE 1.0 and its companion libraries. The setup command downloads Temurin **11.0.29+7** and the **Stanford CoreNLP 3.6.0** code and models required by SPICE. It verifies published checksums and installs the shared resources under `outputs/evaluation_dependencies/`, not in any experiment. Allow internet access to PyPI, the Adoptium release on GitHub, and Maven Central during setup.

The Java scorer uses the original COCO tokenization and metrics: BLEU-1–4, METEOR, ROUGE-L, CIDEr, and SPICE. **SPIDEr = (CIDEr + SPICE) / 2**, both across the dataset and for each audio item. The adapter omits the optional native LMDB cache for portable SPICE execution; it does not change the score calculation. METEOR and SPICE have 2 GiB and 8 GiB heap limits respectively. Leave sufficient host memory in addition to the training process and any preloaded features. Third-party executables and models are acquired from their publishers, not redistributed in this repository; consult their upstream licenses before redistributing them.

To use a cluster module or an installed Java runtime instead of downloading Temurin, point `ASE_SDA_JAVA` at its executable and run the same resource setup with `--system-java`:

```powershell
$env:ASE_SDA_JAVA = 'C:\path\to\jdk-11\bin\java.exe'  # replace with your installed path
uv run --locked -m tools.setup_caption_evaluation --system-java
```

Use Java 11 if possible (SPICE 1.0 requires Java 8–14 for Nashorn). On a cluster, load a Java 11 module and set `ASE_SDA_JAVA` to its `java`, or use the bundled runtime on a supported platform. Set `ASE_SDA_EVALUATION_HOME` before setup and training to share the resources at a different location. Keep Java and the resources accessible from compute nodes. The bundled setup is verified on Windows x64; Linux and macOS have download paths but were not exercised with the Windows lock.

To run the actual metric regression after setup:

```powershell
uv run --locked -m unittest discover -s tests -p test_caption_metrics.py -v
```

Full training, standalone validation, and evaluation fail with a setup error if required scoring resources cannot be found. `--skip-validation` and `--smoke` are diagnostic modes, not substitutes for that setup. They cannot produce a validation-selected checkpoint.

The managed entry point runs on one Lightning device. It does not shard corpus scoring or manage experiment IDs across distributed training ranks. DataLoader workers are independent of this device count.

## 3. Data and pretrained assets

Follow the [Clotho download instructions](./README.md#2-download-the-clotho-audio). The bundled caption CSVs and configured paths keep development, validation, and evaluation separate. Clotho paths in [settings/settings.yaml](./settings/settings.yaml) are relative to the repository root unless given as absolute paths.

The first normal run may download the `facebook/bart-base` decoder config. CLAP and Dasheng audio weights are downloaded only for online mode or audio feature extraction. BEATs extraction or online use requires the official source and weights documented in [ENCODER_MIGRATION.md](./ENCODER_MIGRATION.md). Offline training needs the matching consolidated features, not the WAVs, the audio backbone code, or its weight tensors.

## 4. Older checkpoints

Checkpoints made before experiment IDs did not save enough provenance to restore a managed experiment. Use `--init-weights <old-file>` to start a new experiment with compatible downstream weights. For standalone validation of a legacy Lightning checkpoint, supply its original `--config` and `--checkpoint`; the output records the checkpoint path and uses an ID derived from its prior run directory. Legacy held-out evaluation also requires that the checkpoint identifies itself as the validation SPIDEr best and contains the validation-selected beam size. Older diagnostic checkpoints without a selected beam cannot run held-out evaluation.
