#!/bin/bash
# Held-out NL perplexity of reference models (nl_reference.py), CPU.
#SBATCH --job-name=nl_ref
#SBATCH --output=logs/g3_mix/nl_reference_%j.out
#SBATCH --error=logs/g3_mix/nl_reference_%j.err
#SBATCH --time=06:00:00
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --partition=batch
set -eo pipefail
source env.sh
set -u
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OMP_NUM_THREADS=16
python -u gemma3_270m_mix/nl_reference.py --model base=models/gemma-3-270m --model e1=ckpt/gemma3-270m/e1_fen_move
