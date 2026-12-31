#!/bin/bash
#SBATCH --job-name=g4e1_tok
#SBATCH --output=logs/g4e1/prepare_tokenizer_%j.out
#SBATCH --error=logs/g4e1/prepare_tokenizer_%j.err
#SBATCH --time=00:30:00
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --partition=batch
set -eo pipefail
source env.sh
set -u
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
test -f data/gemma4_e1/tokenizer/tokenizer.json || python -u gemma4_e1/build_data.py --prepare-tokenizer
