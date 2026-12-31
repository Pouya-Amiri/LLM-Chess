#!/bin/bash
# Array task i = experiment i (0..3): index, full audit, sample decode.
#SBATCH --job-name=g3s_audit
#SBATCH --output=logs/g3_270m/audit_%A_%a.out
#SBATCH --error=logs/g3_270m/audit_%A_%a.err
#SBATCH --array=0-3
#SBATCH --time=10:00:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --partition=batch
set -eo pipefail
source env.sh
set -u
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
EXPS=(e1_fen_move e2_fen_k_moves e3_fen_move_next_fen e4_fen_move_chess_vocab)
EXP=${EXPS[$SLURM_ARRAY_TASK_ID]}
python -u gemma3_270m/build_data.py --build-index "$EXP"
python -u gemma3_270m/build_data.py --audit "$EXP"
python -u gemma3_270m/build_data.py --verify "$EXP"
