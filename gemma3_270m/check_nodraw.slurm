#!/bin/bash
# CPU gate before the legalnodraw benchmarks: bench_selftest.py (harness unchanged for legal/greedy) + check_nodraw.py
#SBATCH --job-name=c_nodraw
#SBATCH --output=logs/g3_270m/check_nodraw_%j.out
#SBATCH --error=logs/g3_270m/check_nodraw_%j.err
#SBATCH --time=06:00:00
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --partition=batch
set -eo pipefail
source env.sh
set -u
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=8
sha256sum gemma3_270m/bench.py gemma3_270m/chess_vocab.py shared/bench_eval.py shared/fen_format.py
python -u gemma3_270m/bench_selftest.py
python -u gemma3_270m/check_nodraw.py --experiments e4_fen_move_chess_vocab,e1_fen_move --games 40
