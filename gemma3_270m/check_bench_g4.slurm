#!/bin/bash
# Gate before the Gemma 4 E2B e1 benchmarks: bench_selftest (existing modes unchanged) + check_bench_g4.py (CPU).
#   sbatch [--export=ALL,MODEL_DIR=...,EXTRA=--allow-incomplete] gemma3_270m/check_bench_g4.slurm
#SBATCH --job-name=c_g4
#SBATCH --output=logs/g3_270m/check_bench_g4_%j.out
#SBATCH --error=logs/g3_270m/check_bench_g4_%j.err
#SBATCH --time=08:00:00
#SBATCH --cpus-per-task=16
#SBATCH --mem=128G
#SBATCH --partition=batch
set -eo pipefail
source env.sh
set -u
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=16
MODEL_DIR="${MODEL_DIR:-ckpt/gemma4-e2b-e1}"
sha256sum gemma3_270m/bench.py
python -u gemma3_270m/bench_selftest.py
python -u gemma3_270m/check_bench_g4.py --model-dir "$MODEL_DIR" ${EXTRA:-}
