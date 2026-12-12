#!/bin/bash
# Diagnostic smoke: 1 epoch on 20 training batches + 2 validation batches (no COCO scoring).
# Follow SETUP.md and prepare Clotho and the selected encoder before submitting.
# Submit from that folder: sbatch hpc/smoke_test.sbatch (add --account if required).
#SBATCH --job-name=asesda-smoke
#SBATCH --nodes=1
#SBATCH --tasks-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=24G
#SBATCH --gres=gpu:1
#SBATCH --time=00:45:00
#SBATCH --output=%x_%j.out

set -euo pipefail
echo "Job $SLURM_JOB_ID on $(hostname) at $(date)"
nvidia-smi || true

cd "$SLURM_SUBMIT_DIR"
# Optional: add --encoder clap, dasheng, or beats. If those features were
# already extracted, add --feature-mode offline to use the cache.
uv run --locked --no-sync lightningTrain.py --mode train --smoke

echo "Finished at $(date)"
