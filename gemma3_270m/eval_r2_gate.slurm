#!/bin/bash
# Post-training gate of RL round 2 (eval_r2_gate.py); the benchmark jobs depend on it with afterok.
#SBATCH --job-name=g_rlr2
#SBATCH --output=logs/g3_270m/eval_r2_gate_%j.out
#SBATCH --error=logs/g3_270m/eval_r2_gate_%j.err
#SBATCH --time=1-00:00:00
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --partition=batch
set -eo pipefail
source env.sh
set -u
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=8
python -u gemma3_270m/eval_r2_gate.py --run-dir "$OUTPUT_DIR" --pool-dir "$POOL_DIR" ${EXTRA_ARGS:-}
