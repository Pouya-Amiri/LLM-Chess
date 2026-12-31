#!/bin/bash
#SBATCH --job-name=corpus_tokprep
#SBATCH --output=logs/corpus_prep_%j.out
#SBATCH --error=logs/corpus_prep_%j.err
#SBATCH --time=01:00:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --partition=batch
set -euo pipefail
source env.sh
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
mkdir -p logs
python -u shared/prepare_data.py --prepare-tokenizer
python -u shared/prepare_data.py --source-preflight
