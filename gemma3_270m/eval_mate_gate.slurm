#!/bin/bash
# Post-training gate (eval_mate_gate.py): no regression on ordinary positions, better mating, KQK/KRK conversion
# against Stockfish. The benchmark jobs depend on it with afterok.
#SBATCH --job-name=g_rlmate
#SBATCH --output=logs/g3_270m/eval_mate_gate_%j.out
#SBATCH --error=logs/g3_270m/eval_mate_gate_%j.err
#SBATCH --time=06:00:00
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --partition=batch
set -eo pipefail
source env.sh
set -u
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=8
python -u gemma3_270m/eval_mate_gate.py --run-dir "$OUTPUT_DIR" --pool-dir "$POOL_DIR"
