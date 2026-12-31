#!/bin/bash
#SBATCH --job-name=corpus_audit
#SBATCH --output=logs/corpus_audit_%j.out
#SBATCH --error=logs/corpus_audit_%j.err
#SBATCH --time=06:00:00
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --partition=batch
set -euo pipefail
source env.sh
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
mkdir -p logs
python -u shared/prepare_data.py --build-index
python -u shared/prepare_data.py --audit
python -u shared/prepare_data.py --verify
