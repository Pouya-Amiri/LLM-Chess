#!/bin/bash
# Mate-aware RL pool (build_pool_mate.py): own-game positions + Syzygy-labelled KQK/KRK; every legal move scored.
#SBATCH --job-name=p_mate
#SBATCH --output=logs/g3_270m/pool_mate_%j.out
#SBATCH --error=logs/g3_270m/pool_mate_%j.err
#SBATCH --time=12:00:00
#SBATCH --cpus-per-task=40
#SBATCH --mem=48G
#SBATCH --partition=batch
set -eo pipefail
source env.sh
set -u
python -u gemma3_270m/build_pool_mate.py --games-glob "$GAMES_DIR/task_*/games.pgn" --games-player "$PLAYER" \
    --output-dir "$POOL_DIR" --game-positions 100000 --synthetic-per-kind 6000 --eval-nodes 20000 \
    --workers $((SLURM_CPUS_PER_TASK - 1))
