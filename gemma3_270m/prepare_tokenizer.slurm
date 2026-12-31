#!/bin/bash
#SBATCH --job-name=g3s_tokprep
#SBATCH --output=logs/g3_270m/prep_%j.out
#SBATCH --error=logs/g3_270m/prep_%j.err
#SBATCH --time=00:30:00
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --partition=batch
set -eo pipefail
source env.sh
set -u
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
python -u gemma3_270m/build_data.py --prepare-tokenizer
