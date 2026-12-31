#!/bin/bash
# One task per bucket: the e5 (action-value) slice of the bucket (build_data_e5.py; skips finished buckets).
#SBATCH --job-name=b5_build
#SBATCH --output=logs/g3_270m/build_e5/build_%A_%a.out
#SBATCH --error=logs/g3_270m/build_e5/build_%A_%a.err
#SBATCH --array=0-511%64
#SBATCH --time=10:00:00
#SBATCH --cpus-per-task=2
#SBATCH --mem=48G
#SBATCH --partition=batch
set -eo pipefail
source env.sh
set -u
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
echo "host $(hostname) task $SLURM_ARRAY_TASK_ID"
python -u gemma3_270m/build_data_e5.py --bucket "$SLURM_ARRAY_TASK_ID"
