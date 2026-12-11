# Setup for training

How the audio encoders work is described in `ENCODER_MIGRATION.md`. This file
covers what has to be installed and downloaded before training runs.

## 1. Environment

Python 3.10 or newer (3.10 to 3.12 tested in practice; avoid 3.13+ for now).

```bash
python3.11 -m venv .venv && source .venv/bin/activate    # or a conda env
pip install torch torchaudio   # pick the build matching your CUDA version on the cluster
pip install -r requirements.txt
```

## 2. Caption metrics (`coco_caption`)

`eval_metrics.py` imports `coco_caption` (pycocotools and pycocoevalcap) to
compute BLEU, METEOR, ROUGE-L, CIDEr, SPICE and SPIDEr at the end of each
validation epoch. SPIDEr picks the best checkpoint and drives early stopping.
It comes from the DCASE evaluation tools:

```bash
git clone https://github.com/audio-captioning/caption-evaluation-tools /tmp/cet
cp -r /tmp/cet/coco_caption ./coco_caption
```

SPICE also needs two Stanford CoreNLP jars. `coco_caption/get_stanford_models.sh`
downloads them from nlp.stanford.edu, which is often unreachable, so take them
from Maven Central instead:

```bash
cd coco_caption/pycocoevalcap/spice/lib
curl -LO https://repo1.maven.org/maven2/edu/stanford/nlp/stanford-corenlp/3.6.0/stanford-corenlp-3.6.0.jar
curl -LO https://repo1.maven.org/maven2/edu/stanford/nlp/stanford-corenlp/3.6.0/stanford-corenlp-3.6.0-models.jar
cd ../../../..
```

METEOR and SPICE run in Java: install it locally (`brew install openjdk` on a
Mac) or load it on the cluster (e.g. `module load jdk`). SPICE uses about 8 GB
of RAM and METEOR about 2 GB, so request at least 12 GB in batch jobs.

## 3. Data

Clotho is expected in `../data` (`development/`, `validation/`, `evaluation/`
and the `clotho_captions_*.csv` files). Change the `*_clotho_*` entries under
`audio_args` in `settings/settings.yaml` if it lives elsewhere. Training uses
Clotho development + validation; validation and testing use Clotho evaluation.

## 4. Encoder weights

CLAP and Dasheng are downloaded from the Hugging Face Hub on first use, as is
the `facebook/bart-base` config for the decoder, so the first run needs
internet access (or a pre-filled `HF_HOME`). BEATs needs the official source on
`PYTHONPATH` and a checkpoint passed with `--beats-checkpoint`; see
`ENCODER_MIGRATION.md`.

## 5. Run

```bash
python lightningTrain.py --mode train --smoke   # 1 short epoch to check everything runs
python lightningTrain.py --mode train           # full training
python lightningTrain.py --mode train --encoder clap
```

On a cluster: `sbatch hpc/smoke_test.sbatch` from this folder (edit its Java
module and environment activation lines first).

On a Mac, Lightning uses the Apple GPU (MPS); set
`PYTORCH_ENABLE_MPS_FALLBACK=1` so operations MPS lacks fall back to the CPU.
