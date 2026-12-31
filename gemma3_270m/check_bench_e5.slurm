#!/bin/bash
# CPU gate before the e5 benchmarks (check_bench_e5.py), on the final e5 model.
#SBATCH --job-name=c_e5bench
#SBATCH --output=logs/g3_270m/check_bench_e5_%j.out
#SBATCH --error=logs/g3_270m/check_bench_e5_%j.err
#SBATCH --time=06:00:00
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --partition=batch
set -eo pipefail
source env.sh
set -u
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=8
sha256sum gemma3_270m/bench.py gemma3_270m/chess_vocab.py gemma3_270m/chess_vocab_av.py shared/bench_eval.py shared/fen_format.py
python -u gemma3_270m/bench_selftest.py
python -u gemma3_270m/check_bench_e5.py
