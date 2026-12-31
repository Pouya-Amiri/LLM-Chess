#!/bin/bash
# A 270M model's own training games (CPU array): task i plays game ids [i*125, (i+1)*125).
#   sbatch --export=ALL,EXP=e4_fen_move_chess_vocab,DECODING=legalnodraw,PLAYER="Gemma 3 270M e4",GAMES_DIR=... play_games_rl.slurm
#   optional: MODEL_DIR (default ckpt/gemma3-270m/$EXP), EXTRA_ARGS (e.g. "--elo-max 2600 --seed 20261107")
#SBATCH --job-name=g_rl
#SBATCH --output=logs/g3_270m/games_rl/games_%A_%a.out
#SBATCH --error=logs/g3_270m/games_rl/games_%A_%a.err
#SBATCH --array=0-39
#SBATCH --time=12:00:00
#SBATCH --cpus-per-task=8
#SBATCH --mem=24G
#SBATCH --partition=batch
set -eo pipefail
source env.sh
set -u
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=8
python -u gemma3_270m/play_games_rl.py --experiment "$EXP" --decoding "$DECODING" --player-name "$PLAYER" \
    --output-dir "$GAMES_DIR" --task "$SLURM_ARRAY_TASK_ID" --games-per-task 125 --concurrent 32 --sf-workers 8 --threads 8 \
    ${MODEL_DIR:+--model-dir "$MODEL_DIR"} ${EXTRA_ARGS:-}
