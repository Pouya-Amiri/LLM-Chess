#!/bin/bash
# RL round-2 pool (build_pool_r2.py): screening of the model's own moves, 1M-node labels, Syzygy 3-4-5 labels.
#SBATCH --job-name=p_r2
#SBATCH --output=logs/g3_270m/pool_r2_%j.out
#SBATCH --error=logs/g3_270m/pool_r2_%j.err
#SBATCH --time=1-00:00:00
#SBATCH --cpus-per-task=40
#SBATCH --mem=64G
#SBATCH --partition=batch
set -eo pipefail
source env.sh
set -u
python -u gemma3_270m/build_pool_r2.py --games-glob "$GAMES_DIR/task_*/games.pgn" --games-player "$PLAYER" \
    --output-dir "$POOL_DIR" --workers $((SLURM_CPUS_PER_TASK - 1))
