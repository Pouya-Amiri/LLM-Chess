#!/bin/bash
# Position-level comparison of the SFT models (compare_sft.py positions), one array task per model; CPU only.
#   sbatch --array=0-7 gemma3_270m/compare_sft_e2.slurm (e2 only, sharded)
#SBATCH --job-name=cmp_sft_e2
#SBATCH --output=logs/g3_270m/compare_sft_e2_%A_%a.out
#SBATCH --error=logs/g3_270m/compare_sft_e2_%A_%a.err
#SBATCH --time=10:00:00
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --partition=batch
set -eo pipefail
source env.sh
set -u
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=8
# e2 writes its own list twice per position (legal + greedy), ~50 s per position on 8 CPUs: 8 shards
python -u gemma3_270m/compare_sft.py positions --model e2 --shards 8 --shard "$SLURM_ARRAY_TASK_ID" --out-dir logs/g3_270m/compare_sft
