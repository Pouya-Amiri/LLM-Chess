#!/bin/bash
# Gate before e0_pgn_continuation benchmarks: bench_selftest (existing modes unchanged) + check_bench_pgn.py.
#   sbatch --export=ALL,MODEL_DIR=models/gemma-3-270m gemma3_270m/check_bench_pgn.slurm
#SBATCH --job-name=c_e0p
#SBATCH --output=logs/g3_270m/check_bench_pgn_%j.out
#SBATCH --error=logs/g3_270m/check_bench_pgn_%j.err
#SBATCH --time=04:00:00
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --partition=batch
set -eo pipefail
source env.sh
set -u
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=8
sha256sum gemma3_270m/bench.py "$MODEL_DIR/model.safetensors"
[[ "${SKIP_SELFTEST:-0}" == 1 ]] || python -u gemma3_270m/bench_selftest.py
python -u gemma3_270m/check_bench_pgn.py --model-dir "$MODEL_DIR"
