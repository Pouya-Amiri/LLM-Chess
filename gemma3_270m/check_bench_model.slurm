#!/bin/bash
# CPU gate before an e2/e3 benchmark (the benchmark jobs depend on it with afterok):
#   bench_selftest.py   harness format, scoring, game-end rules, Elo fit (incl. strong players), 2 games vs Stockfish
#   check_bench_model.py  bench.py's Policy vs an independent implementation, with this experiment's final model
#     sbatch --export=ALL,EXP=e2_fen_k_moves gemma3_270m/check_bench_model.slurm
#SBATCH --job-name=c_bench
#SBATCH --output=logs/g3_270m/check_bench_%x_%j.out
#SBATCH --error=logs/g3_270m/check_bench_%x_%j.err
#SBATCH --time=04:00:00
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --partition=batch
set -eo pipefail
source env.sh
set -u
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=8
EXP="${EXP:?set EXP}"
MODEL_DIR="${MODEL_DIR:-ckpt/gemma3-270m/$EXP}"
test -f "$MODEL_DIR/TRAINING_COMPLETE"
sha256sum gemma3_270m/bench.py gemma3_270m/chess_vocab.py shared/bench_eval.py shared/fen_format.py
python -u gemma3_270m/bench_selftest.py
python -u gemma3_270m/check_bench_model.py --experiment "$EXP" --model-dir "$MODEL_DIR" --rows 100
