#!/bin/bash
# One GPU allocation: the standard smoke gate (smoke_test.slurm), then training (train.slurm), so the
# experiment waits in the GPU queue once. Later chained train.slurm jobs resume. EXP=...
#SBATCH --job-name=st_e5
#SBATCH --output=logs/g3_270m/smoke_then_train_%x_%j.out
#SBATCH --error=logs/g3_270m/smoke_then_train_%x_%j.err
#SBATCH --time=5-00:00:00
#SBATCH --gpus=a100:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=96G
#SBATCH --partition=gpu-a100-80g
set -eo pipefail
EXP="${EXP:?set EXP}"
export EXP
bash gemma3_270m/smoke_test.slurm
bash gemma3_270m/train.slurm
