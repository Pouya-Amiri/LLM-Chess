#!/bin/bash
#SBATCH --job-name=corpus_tokenize
#SBATCH --output=logs/corpus_tokenize_%A_%a.out
#SBATCH --error=logs/corpus_tokenize_%A_%a.err
#SBATCH --array=0-511%32
#SBATCH --time=04:00:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --partition=batch
set -euo pipefail
source env.sh
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
mkdir -p logs
python -u shared/prepare_data.py --bucket "$SLURM_ARRAY_TASK_ID"
