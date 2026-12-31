#!/bin/bash
# special_moves.py (CPU). CMD=data: array 0-511 over lookup buckets; CMD=merge; CMD=eval MODEL=e1|...; CMD=games.
#SBATCH --job-name=sp_moves
#SBATCH --output=logs/g3_270m/special_moves/slurm_%x_%A_%a.out
#SBATCH --error=logs/g3_270m/special_moves/slurm_%x_%A_%a.err
#SBATCH --time=04:00:00
#SBATCH --cpus-per-task=8
#SBATCH --mem=24G
#SBATCH --partition=batch
set -eo pipefail
source env.sh
set -u
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=8
case "$CMD" in
  data)  python -u gemma3_270m/special_moves.py data --bucket "$SLURM_ARRAY_TASK_ID" ;;
  merge) python -u gemma3_270m/special_moves.py merge ;;
  eval)  python -u gemma3_270m/special_moves.py eval --model "$MODEL" ;;
  games) python -u gemma3_270m/special_moves.py games --workers 16 ;;
esac
