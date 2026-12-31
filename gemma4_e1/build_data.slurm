#!/bin/bash
# One task per lookup bucket (skips finished buckets). Up to 3 attempts per task, so a transient node
# fault does not stall the chain; a deterministic failure still fails the task after 3 attempts.
#SBATCH --job-name=g4e1_build
#SBATCH --output=logs/g4e1/build/build_%A_%a.out
#SBATCH --error=logs/g4e1/build/build_%A_%a.err
#SBATCH --array=0-511%64
#SBATCH --time=12:00:00
#SBATCH --cpus-per-task=2
#SBATCH --mem=48G
#SBATCH --partition=batch
set -o pipefail
source env.sh
set -u
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
B=$SLURM_ARRAY_TASK_ID
echo "host $(hostname) task $B"
for attempt in 1 2 3; do
    python -u gemma4_e1/build_data.py --bucket "$B" && break
    echo "attempt $attempt failed on $(hostname)" >&2; sleep 60
done
test -f "data/gemma4_e1/e1_fen_move/manifests/bucket_$(printf %04d "$B").json"
