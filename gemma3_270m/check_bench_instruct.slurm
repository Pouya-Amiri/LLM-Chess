#!/bin/bash
# Gate before the e0 (instruct, zero-shot) benchmarks: bench_selftest (existing modes unchanged) + check_bench_instruct.py
#SBATCH --job-name=c_e0
#SBATCH --output=logs/g3_270m/check_bench_instruct_%j.out
#SBATCH --error=logs/g3_270m/check_bench_instruct_%j.err
#SBATCH --time=04:00:00
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --partition=batch
set -eo pipefail
source env.sh
set -u
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=8
sha256sum gemma3_270m/bench.py gemma3_270m/chess_vocab.py shared/bench_eval.py shared/fen_format.py
python -u gemma3_270m/bench_selftest.py
python -u gemma3_270m/check_bench_instruct.py --model-dir "${MODEL_DIR:-models/gemma-3-270m-it}"
