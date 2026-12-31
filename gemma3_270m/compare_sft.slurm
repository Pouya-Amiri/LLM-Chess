#!/bin/bash
# Position-level comparison of the SFT models (compare_sft.py positions), one array task per model; CPU only.
#   sbatch --array=0-4 gemma3_270m/compare_sft.slurm ; then compare_sft_report.slurm (afterok)
#SBATCH --job-name=cmp_sft
#SBATCH --output=logs/g3_270m/compare_sft_%A_%a.out
#SBATCH --error=logs/g3_270m/compare_sft_%A_%a.err
#SBATCH --time=12:00:00
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --partition=batch
set -eo pipefail
source env.sh
set -u
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=8
MODELS=(e1 e2 e3 e4 e4mate)
python -u gemma3_270m/compare_sft.py positions --model "${MODELS[$SLURM_ARRAY_TASK_ID]}" --out-dir logs/g3_270m/compare_sft
