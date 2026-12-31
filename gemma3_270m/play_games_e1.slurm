#!/bin/bash
# e1's own training games for on-policy RL (CPU array): task i plays game ids [i*125, (i+1)*125).
#SBATCH --job-name=g_e1
#SBATCH --output=logs/g3_270m/games_e1/games_%A_%a.out
#SBATCH --error=logs/g3_270m/games_e1/games_%A_%a.err
#SBATCH --array=0-39
#SBATCH --time=12:00:00
#SBATCH --cpus-per-task=8
#SBATCH --mem=24G
#SBATCH --partition=batch
set -eo pipefail
source env.sh
set -u
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=8
GAMES_DIR="${GAMES_DIR:-data/gemma3_270m_rl/e1_games_r1}"
python -u gemma3_270m/play_games_e1.py --output-dir "$GAMES_DIR" --task "$SLURM_ARRAY_TASK_ID" --games-per-task 125 \
    --concurrent 32 --sf-workers 8 --threads 8 ${EXTRA_ARGS:-}
