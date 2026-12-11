#!/bin/bash
# Tiny smoke-test job: checks that you can submit, get a GPU, and see it.
# Submit with:  sbatch test_queue.sbatch
#SBATCH --job-name=queue-test
#SBATCH --nodes=1
#SBATCH --tasks-per-node=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=2G
#SBATCH --gres=gpu:1
#SBATCH --time=00:05:00
#SBATCH --output=%x_%j.out
#SBATCH --account=torch_pr_1469_general
# Optional: pin a GPU type (may wait longer in the queue)
##SBATCH --constraint=h200

echo "Job $SLURM_JOB_ID started on $(hostname) at $(date)"
echo "Partition: $SLURM_JOB_PARTITION | CPUs: $SLURM_CPUS_ON_NODE"
echo "CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES"
nvidia-smi || echo "nvidia-smi not available"
echo "Finished at $(date)"
