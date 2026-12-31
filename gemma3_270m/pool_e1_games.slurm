#!/bin/bash
# RL pool from e1's own games only (prepare_rl_pool.py: every legal move scored by forced-root Stockfish, 20k nodes).
#SBATCH --job-name=p_e1
#SBATCH --output=logs/g3_270m/pool_e1_games_%j.out
#SBATCH --error=logs/g3_270m/pool_e1_games_%j.err
#SBATCH --time=10:00:00
#SBATCH --cpus-per-task=40
#SBATCH --mem=48G
#SBATCH --partition=batch
set -eo pipefail
source env.sh
set -u
GAMES_DIR="${GAMES_DIR:-data/gemma3_270m_rl/e1_games_r1}"
POOL_DIR="${POOL_DIR:-data/gemma3_270m_rl/pool_e1_games_r1}"
python -u shared/prepare_rl_pool.py --output-dir "$POOL_DIR" --train-count 120000 --validation-count 1000 \
    --position-nodes 1500 --eval-nodes 20000 --mix-searchless 0 --mix-stockfish 0 --mix-perturbed 0 --mix-games 1 \
    --games-glob "$GAMES_DIR/task_*/games.pgn" --games-player "Gemma 3 270M" --workers $((SLURM_CPUS_PER_TASK - 1))
