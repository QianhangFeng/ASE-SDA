#!/bin/bash
# Diagnostic smoke: 1 epoch on 20 training batches + 2 validation batches (no COCO scoring).
# Submit from the ASE-SDA folder:  sbatch hpc/smoke_test.sbatch
#SBATCH --job-name=asesda-smoke
#SBATCH --nodes=1
#SBATCH --tasks-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=24G
#SBATCH --gres=gpu:1
#SBATCH --time=00:45:00
#SBATCH --output=%x_%j.out
#SBATCH --account=torch_pr_1469_general

set -euo pipefail
echo "Job $SLURM_JOB_ID on $(hostname) at $(date)"
nvidia-smi || true

# Python environment created as in SETUP.md. Adjust to however you activate it on the cluster.
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate asesda

cd "$SLURM_SUBMIT_DIR"
python lightningTrain.py --mode train --smoke   # add --encoder clap|dasheng|beats to pick the backbone

echo "Finished at $(date)"
